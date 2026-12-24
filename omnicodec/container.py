"""Unified .omni binary container format for images, audio, and video."""

from __future__ import annotations

import mimetypes
import struct
import zlib
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

import msgpack
import zstandard as zstd

MAGIC = b"OMNI"
FORMAT_VERSION = 1
OMNI_MIME_TYPE = "application/vnd.omnicodec.omni"
MAX_HEADER_BYTES = 16 * 1024 * 1024  # 16 MiB cap per docs/OMNI_FORMAT_SPEC.md §4
MAX_CHUNK_BYTES = 512 * 1024 * 1024  # 512 MiB cap per docs/OMNI_FORMAT_SPEC.md §4
mimetypes.add_type(OMNI_MIME_TYPE, ".omni")

_ZSTD_COMPRESSOR = zstd.ZstdCompressor(level=3)
_ZSTD_DECOMPRESSOR = zstd.ZstdDecompressor()


def _decompress_zstd_bounded(payload: bytes, max_bytes: int, label: str = "payload") -> bytes:
    """Decompress Zstd while strictly capping expanded output to `max_bytes`."""
    try: cs = int(getattr(zstd.get_frame_parameters(payload), "content_size", -1))
    except Exception as exc: raise ValueError(f"Invalid Zstd {label} frame: {exc}") from exc
    if 0 < cs < (1 << 63) and cs > max_bytes: raise ValueError(f"Zstd {label} exceeds max size ({cs} > {max_bytes})")
    out = bytearray()
    try:
        with _ZSTD_DECOMPRESSOR.stream_reader(payload) as r:
            while chunk := r.read(min(1024 * 1024, max_bytes - len(out) + 1)):
                if len(out) + len(chunk) > max_bytes: raise ValueError(f"Zstd {label} exceeds max expanded size ({max_bytes})")
                out.extend(chunk)
    except zstd.ZstdError as exc: raise ValueError(f"Failed to decompress Zstd {label}: {exc}") from exc
    return bytes(out)


class OmniRoute(IntEnum):
    """Auto-selected specialized compression route stored in the .omni header."""

    # Image routes
    IMAGE_VECTOR = 10
    IMAGE_DOCUMENT_UI = 11
    IMAGE_PHOTO = 12
    IMAGE_ILLUSTRATION = 13

    # Audio routes
    AUDIO_SPEECH = 20
    AUDIO_MUSIC = 21
    AUDIO_AMBIENT_SFX = 22

    # Video routes
    VIDEO_TALKING_HEAD = 30
    VIDEO_SCREEN = 31
    VIDEO_GENERAL = 32
    VIDEO_STATIC_CAM = 33

    @property
    def media_type(self) -> str:
        if 10 <= self.value < 20:
            return "image"
        if 20 <= self.value < 30:
            return "audio"
        if 30 <= self.value < 40:
            return "video"
        return "unknown"


class ChunkType(IntEnum):
    """Typed payload chunks inside an .omni container."""

    BASE_SCAFFOLD = 1
    SEMANTIC_HINT = 2
    ROI_PATCHES = 3
    VECTOR_SVG = 4
    AUDIO_TOKENS = 5
    VIDEO_BASE_STREAM = 6
    VIDEO_BG_IMAGE = 7
    VIDEO_AUDIO_STREAM = 8
    VIDEO_MASK_STREAM = 9
    EXTRA_BLOB = 10
    ALPHA_MASK = 11
    LOSSLESS_PATCHES = 12
    ICC_PROFILE = 13
    VIDEO_HDR_METADATA = 14


class ChunkCompression(IntEnum):
    RAW = 0
    ZSTD = 1


@dataclass
class OmniChunk:
    chunk_type: ChunkType
    data: bytes
    compress: bool = True


@dataclass
class OmniHeader:
    route: OmniRoute
    quality: int = 50
    width: int = 0
    height: int = 0
    fps: float = 0.0
    sample_rate: int = 0
    channels: int = 0
    duration_ms: int = 0
    original_size_bytes: int = 0
    original_format: str = ""
    model_id: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "route": int(self.route),
            "media_type": self.route.media_type,
            "route_name": self.route.name,
            "quality": int(self.quality),
            "w": int(self.width),
            "h": int(self.height),
            "fps": float(self.fps),
            "sr": int(self.sample_rate),
            "ch": int(self.channels),
            "dur": int(self.duration_ms),
            "orig_sz": int(self.original_size_bytes),
            "orig_fmt": self.original_format,
            "model": self.model_id,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "OmniHeader":
        return cls(
            route=OmniRoute(d["route"]),
            quality=int(d.get("quality", 50)),
            width=int(d.get("w", 0)),
            height=int(d.get("h", 0)),
            fps=float(d.get("fps", 0.0)),
            sample_rate=int(d.get("sr", 0)),
            channels=int(d.get("ch", 0)),
            duration_ms=int(d.get("dur", 0)),
            original_size_bytes=int(d.get("orig_sz", 0)),
            original_format=str(d.get("orig_fmt", "")),
            model_id=str(d.get("model", "")),
            extra=dict(d.get("extra", {})),
        )


@dataclass
class OmniContainer:
    """In-memory representation of a .omni file with layer-level introspection."""

    header: OmniHeader
    chunks: list[OmniChunk] = field(default_factory=list)
    stored_chunk_sizes: dict[str, int] = field(default_factory=dict)

    def add_chunk(self, chunk_type: ChunkType, data: bytes, compress: bool = True) -> None:
        self.chunks.append(OmniChunk(chunk_type=chunk_type, data=data, compress=compress))

    def get_chunk(self, chunk_type: ChunkType) -> bytes | None:
        for chunk in self.chunks:
            if chunk.chunk_type == chunk_type:
                return chunk.data
        return None

    def get_chunks(self, chunk_type: ChunkType) -> list[bytes]:
        return [c.data for c in self.chunks if c.chunk_type == chunk_type]

    def to_bytes(self) -> bytes:
        header_raw = msgpack.packb(self.header.to_dict(), use_bin_type=True)
        header_zstd = _ZSTD_COMPRESSOR.compress(header_raw)

        flags = 0
        out = bytearray()
        out.extend(MAGIC)
        out.extend(struct.pack(">BBBI", FORMAT_VERSION, flags, int(self.header.route), len(header_zstd)))
        out.extend(header_zstd)
        out.extend(struct.pack(">H", len(self.chunks)))

        self.stored_chunk_sizes = {"HEADER": len(out)}

        for chunk in self.chunks:
            if chunk.compress:
                compressed = _ZSTD_COMPRESSOR.compress(chunk.data)
                if len(compressed) < len(chunk.data):
                    payload = compressed
                    comp_flag = ChunkCompression.ZSTD
                else:
                    payload = chunk.data
                    comp_flag = ChunkCompression.RAW
            else:
                payload = chunk.data
                comp_flag = ChunkCompression.RAW

            out.extend(struct.pack(">BBI", int(chunk.chunk_type), int(comp_flag), len(payload)))
            out.extend(payload)
            key = chunk.chunk_type.name
            self.stored_chunk_sizes[key] = self.stored_chunk_sizes.get(key, 0) + len(payload) + 6

        crc = zlib.crc32(out) & 0xFFFFFFFF
        out.extend(struct.pack(">I", crc))
        return bytes(out)

    def save(self, path: str | Path) -> int:
        raw = self.to_bytes()
        Path(path).write_bytes(raw)
        return len(raw)

    @classmethod
    def from_bytes(cls, raw: bytes) -> "OmniContainer":
        if len(raw) < 17:
            raise ValueError("Invalid .omni file: too short")
        if raw[:4] != MAGIC:
            raise ValueError(f"Invalid .omni magic bytes: {raw[:4]!r}")

        expected_crc = struct.unpack(">I", raw[-4:])[0]
        actual_crc = zlib.crc32(raw[:-4]) & 0xFFFFFFFF
        if expected_crc != actual_crc:
            raise ValueError(f"Corrupted .omni file: CRC32 mismatch ({actual_crc:#x} != {expected_crc:#x})")

        payload_end = len(raw) - 4
        version, _flags, _route_id, header_len = struct.unpack(">BBBI", raw[4:11])
        if version != FORMAT_VERSION:
            raise ValueError(f"Unsupported .omni format version: {version}")
        if header_len > MAX_HEADER_BYTES or 11 + header_len + 2 > payload_end:
            raise ValueError(f"Invalid or truncated .omni header length ({header_len})")

        offset = 11
        header_raw = _decompress_zstd_bounded(raw[offset : offset + header_len], MAX_HEADER_BYTES, "header")
        offset += header_len
        try:
            header_dict = msgpack.unpackb(header_raw, raw=False, max_str_len=MAX_HEADER_BYTES, max_bin_len=MAX_HEADER_BYTES, max_array_len=65536, max_map_len=65536)
        except Exception as exc:
            raise ValueError(f"Malformed MessagePack header: {exc}") from exc
        if not isinstance(header_dict, dict):
            raise ValueError("Invalid .omni header: expected MessagePack map")
        header = OmniHeader.from_dict(header_dict)

        num_chunks = struct.unpack(">H", raw[offset : offset + 2])[0]
        offset += 2
        if offset + num_chunks * 6 > payload_end:
            raise ValueError(f"Invalid .omni chunk count ({num_chunks}): exceeds remaining bytes")

        stored_sizes: dict[str, int] = {"HEADER": offset}
        chunks: list[OmniChunk] = []

        for idx in range(num_chunks):
            if offset + 6 > payload_end:
                raise ValueError(f"Truncated .omni chunk #{idx} header")
            c_type_id, comp_flag, c_len = struct.unpack(">BBI", raw[offset : offset + 6])
            offset += 6
            if c_len > MAX_CHUNK_BYTES or offset + c_len > payload_end:
                raise ValueError(f"Invalid or truncated .omni chunk #{idx} length ({c_len})")
            payload = raw[offset : offset + c_len]
            offset += c_len

            c_type, comp_enum = ChunkType(c_type_id), ChunkCompression(comp_flag)
            data = _decompress_zstd_bounded(payload, MAX_CHUNK_BYTES, f"chunk #{idx}") if comp_enum == ChunkCompression.ZSTD else payload
            chunks.append(OmniChunk(chunk_type=c_type, data=data, compress=(comp_enum == ChunkCompression.ZSTD)))
            key = c_type.name
            stored_sizes[key] = stored_sizes.get(key, 0) + c_len + 6

        return cls(header=header, chunks=chunks, stored_chunk_sizes=stored_sizes)

    @classmethod
    def load(cls, path: str | Path) -> "OmniContainer":
        return cls.from_bytes(Path(path).read_bytes())

    def inspect_dict(self, total_bytes: int | None = None) -> dict[str, Any]:
        if not self.stored_chunk_sizes:
            total_bytes = len(self.to_bytes())
        elif total_bytes is None:
            total_bytes = sum(self.stored_chunk_sizes.values()) + 4
        ratio = (
            self.header.original_size_bytes / total_bytes
            if total_bytes and self.header.original_size_bytes
            else 0.0
        )
        return {
            "route": self.header.route.name,
            "media_type": self.header.route.media_type,
            "quality": self.header.quality,
            "dimensions": f"{self.header.width}x{self.header.height}" if self.header.width else None,
            "duration_ms": self.header.duration_ms or None,
            "original_bytes": self.header.original_size_bytes,
            "omni_bytes": total_bytes,
            "compression_ratio": round(ratio, 2),
            "model_id": self.header.model_id,
            "layer_breakdown_bytes": self.stored_chunk_sizes,
            "extra": self.header.extra,
        }
