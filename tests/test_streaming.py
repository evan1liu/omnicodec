"""Tests for Task #18: Real streaming chunked audio (<0.2s) & GOP HLS video (~2s + seek) decode."""

from __future__ import annotations

import io
import json
import struct
import wave
from pathlib import Path

import msgpack
import numpy as np
from fastapi.testclient import TestClient

from omnicodec.codecs.audio import (
    get_audio_stream_info,
    iter_decode_audio_chunks,
    make_streaming_wav_header,
)
from omnicodec.codecs.video import (
    build_video_hls_playlist,
    get_video_gop_index,
)
from omnicodec.container import ChunkType, OmniContainer, OmniHeader, OmniRoute
from omnicodec.server.app import SESSION_DIR, app


def test_streaming_wav_header_valid_riff() -> None:
    hdr = make_streaming_wav_header(48000, 2, total_samples=48000)
    assert len(hdr) == 44
    assert hdr[:4] == b"RIFF"
    assert hdr[8:12] == b"WAVE"
    # Verify Python's stdlib wave module parses header + 1 second of 48 kHz stereo PCM cleanly!
    pcm = np.zeros((48000, 2), dtype="<i2").tobytes()
    with wave.open(io.BytesIO(hdr + pcm), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 48000
        assert wf.getnframes() == 48000


def test_video_gop_index_and_hls_playlist_rfc8216() -> None:
    # Build a synthetic multi-GOP DCVC-UF container (3 GOPs x 65 frames @ 30 fps)
    gops = [
        {"i_frame": b"fake_i0", "chunks": [b"c"] * 8, "valids": [8] * 8, "resets": [False] * 8},
        {"i_frame": b"fake_i1", "chunks": [b"c"] * 8, "valids": [8] * 8, "resets": [False] * 8},
        {"i_frame": b"fake_i2", "chunks": [b"c"] * 4, "valids": [8, 8, 8, 5], "resets": [False] * 4},
    ]
    packed = msgpack.packb({"gops": gops, "ew": 1280, "eh": 720, "qp": 46, "num_frames": 160}, use_bin_type=True)
    hdr = OmniHeader(
        route=OmniRoute.VIDEO_GENERAL,
        quality=32,
        width=1280,
        height=720,
        fps=30.0,
        duration_ms=5333,
        original_size_bytes=500000,
        original_format="mp4",
        model_id="omni-video-dcvc-uf-htl+omni-image-v4+omni-audio-v4",
        extra={"codec": "omni_video_dcvc_uf", "num_frames": 160, "encoded_size": [1280, 720]},
    )
    cont = OmniContainer(header=hdr)
    cont.add_chunk(ChunkType.VIDEO_BASE_STREAM, packed, compress=False)

    idx = get_video_gop_index(cont)
    assert idx["kind"] == "video"
    assert idx["streamable_gops"] is True
    assert idx["num_gops"] == 3
    assert idx["gops"][0]["start_frame"] == 0
    assert idx["gops"][0]["num_frames"] == 65
    assert idx["gops"][1]["start_frame"] == 65
    assert idx["gops"][2]["num_frames"] == 30

    m3u8 = build_video_hls_playlist(idx, segment_url_template="/api/stream/video/job1/gop/{gop_idx}.ts")
    assert m3u8.startswith("#EXTM3U\n")
    assert "#EXT-X-PLAYLIST-TYPE:VOD" in m3u8
    assert "/api/stream/video/job1/gop/0.ts" in m3u8
    assert "/api/stream/video/job1/gop/2.ts" in m3u8
    assert m3u8.strip().endswith("#EXT-X-ENDLIST")


def test_stream_api_endpoints_video_index_and_hls(tmp_path: Path) -> None:
    # Stage a synthetic multi-GOP video .omni job directly in SESSION_DIR and test FastAPI routes!
    job_id = "test_stream_vid_01"
    jdir = SESSION_DIR / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    omni_p = jdir / "upload.omni"
    gops = [
        {"i_frame": b"i0", "chunks": [b"c"] * 8, "valids": [8] * 8, "resets": [False] * 8},
        {"i_frame": b"i1", "chunks": [b"c"] * 8, "valids": [8] * 8, "resets": [False] * 8},
    ]
    packed = msgpack.packb({"gops": gops, "ew": 640, "eh": 360, "qp": 46, "num_frames": 130}, use_bin_type=True)
    cont = OmniContainer(
        header=OmniHeader(
            route=OmniRoute.VIDEO_GENERAL,
            quality=32,
            width=640,
            height=360,
            fps=30.0,
            duration_ms=4333,
            original_size_bytes=123456,
            original_format="mp4",
            model_id="omni-video-dcvc-uf-htl",
            extra={"codec": "omni_video_dcvc_uf", "num_frames": 130, "encoded_size": [640, 360]},
        )
    )
    cont.add_chunk(ChunkType.VIDEO_BASE_STREAM, packed, compress=False)
    cont.save(omni_p)

    try:
        client = TestClient(app)
        r_info = client.get(f"/api/stream/info/{job_id}")
        assert r_info.status_code == 200
        d = r_info.json()
        assert d["kind"] == "video"
        assert d["num_gops"] == 2
        assert d["hls_playlist_url"] == f"/api/stream/video/{job_id}/playlist.m3u8"

        r_m3u8 = client.get(d["hls_playlist_url"])
        assert r_m3u8.status_code == 200
        assert "application/vnd.apple.mpegurl" in r_m3u8.headers.get("content-type", "")
        assert f"/api/stream/video/{job_id}/gop/0.ts" in r_m3u8.text
        assert f"/api/stream/video/{job_id}/gop/1.ts" in r_m3u8.text
    finally:
        import shutil

        shutil.rmtree(jdir, ignore_errors=True)


def test_audio_stream_info_and_chunk_iteration(monkeypatch) -> None:
    """Verify OmniAudio-V7 (48 kHz stereo) stream info + streaming PCM16 chunk decode."""
    from omnicodec.neural.audio_v7_codec import MAGIC_V7
    import omnicodec.codecs.audio as aud_mod

    sr, orig_samples = 48_000, 48_000 * 6
    blob = struct.pack("<4sBIII", MAGIC_V7, 1, orig_samples, 44_100 * 6, 0)

    class _FakeV7:
        def decode(self, b: bytes):
            assert b[:4] == MAGIC_V7
            return np.zeros((2, orig_samples), dtype=np.float32), sr

    monkeypatch.setattr(aud_mod, "_get_audio_v7_codec", lambda: _FakeV7())
    cont = OmniContainer(
        header=OmniHeader(
            route=OmniRoute.AUDIO_MUSIC, quality=32, sample_rate=sr, channels=2, duration_ms=6000,
            original_size_bytes=orig_samples * 4, original_format="wav",
            model_id="omni-audio-v7-bihier-flow-rans", extra={"codec": "omni_audio_v7_flow", "orig_channels": 2},
        )
    )
    cont.add_chunk(ChunkType.AUDIO_TOKENS, blob, compress=False)
    info = get_audio_stream_info(cont)
    assert info["streamable"] is True and info["sample_rate"] == 48000 and info["duration_sec"] == 6.0
    chunks = list(iter_decode_audio_chunks(cont, start_sec=2.0, end_sec=5.0, chunk_sec=1.0))
    assert len(chunks) == 3 and sum(len(c) for c in chunks) == sr * 3 * 4


def test_decode_video_gop_segment_with_audio_no_unpack_error(tmp_path: Path, monkeypatch) -> None:
    """Regression test: decode_video_gop_segment(include_audio=True) must unpack PCM16 bytes cleanly (no ValueError)."""
    import subprocess
    import torch
    from PIL import Image
    import omnicodec.codecs.audio as aud_mod
    import omnicodec.codecs.video as vid_mod
    from omnicodec.neural.audio_v7_codec import MAGIC_V7

    ew, eh, fps = 64, 64, 30.0
    sr = 48_000
    orig_samples = sr * 2
    aud_blob = struct.pack("<4sBIII", MAGIC_V7, 1, orig_samples, 44_100 * 2, 0)
    aud_c = OmniContainer(
        header=OmniHeader(
            route=OmniRoute.AUDIO_MUSIC, quality=32, sample_rate=sr, channels=2, duration_ms=2000,
            original_size_bytes=orig_samples * 4, original_format="wav",
            model_id="omni-audio-v7-bihier-flow-rans", extra={"codec": "omni_audio_v7_flow", "orig_channels": 2},
        )
    )
    aud_c.add_chunk(ChunkType.AUDIO_TOKENS, aud_blob, compress=False)

    kf_c = OmniContainer(
        header=OmniHeader(route=OmniRoute.IMAGE_PHOTO, quality=40, width=ew, height=eh, model_id="omni-image-v5.5-e2e-pulse-rans")
    )
    kf_c.add_chunk(ChunkType.BASE_SCAFFOLD, b"OI5Pfake", compress=False)

    packed = msgpack.packb(
        {"gops": [{"i_frame": kf_c.to_bytes(), "chunks": [b"chunk0"], "valids": [4], "resets": [False]}],
         "ew": ew, "eh": eh, "qp": 36, "num_frames": 5},
        use_bin_type=True,
    )
    vid_c = OmniContainer(
        header=OmniHeader(
            route=OmniRoute.VIDEO_GENERAL, quality=40, width=ew, height=eh, fps=fps, duration_ms=167,
            model_id="omni-video-dcvc-uf-htl+omni-image-v5.5+omni-audio-v7",
            extra={"codec": "omni_video_dcvc_uf", "num_frames": 5, "encoded_size": [ew, eh], "dcvc_qp": 36},
        )
    )
    vid_c.add_chunk(ChunkType.VIDEO_BASE_STREAM, packed, compress=False)
    vid_c.add_chunk(ChunkType.VIDEO_AUDIO_STREAM, aud_c.to_bytes(), compress=False)

    class _FakeVidModel:
        def parameters(self):
            return iter([torch.zeros(1)])
        def set_keyframe_rgb(self, kf):
            pass
        def decompress_chunk(self, blob, reset_feature_memory=False):
            return [torch.full((1, 3, eh, ew), 0.35, dtype=torch.float32) for _ in range(4)]

    class _FakeAudV7:
        def decode(self, b: bytes):
            t = np.linspace(0.0, 2.0, orig_samples, endpoint=False, dtype=np.float32)
            tone = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
            return np.stack([tone, tone], axis=0), sr

    monkeypatch.delenv("OMNI_VIDEO_REFINER", raising=False)
    monkeypatch.setattr(vid_mod, "_get_video_dcvc_uf_model", lambda target_sha8=None: (_FakeVidModel(), ""))
    monkeypatch.setattr(vid_mod, "decode_photo_image", lambda c, **kw: (Image.new("RGB", (ew, eh), (40, 80, 120)), Image.new("RGB", (ew, eh))))
    monkeypatch.setattr(aud_mod, "_get_audio_v7_codec", lambda: _FakeAudV7())

    out_ts = tmp_path / "gop0.ts"
    res_p = vid_mod.decode_video_gop_segment(vid_c, 0, out_ts, fmt="ts", include_audio=True)
    assert res_p.exists() and res_p.stat().st_size > 1000
    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", str(out_ts)], text=True
        )
    )
    stream_types = {s.get("codec_type") for s in probe.get("streams", [])}
    assert {"video", "audio"}.issubset(stream_types), f"Expected video+audio streams, got {stream_types}"


def test_video_decode_refiner_disabled_by_default(monkeypatch) -> None:
    """Verify refiner defaults to OFF across Python video.py and standalone native decoder."""
    import inspect
    import sys
    import omnicodec.codecs.video as vid_mod

    monkeypatch.delenv("OMNI_VIDEO_REFINER", raising=False)
    assert vid_mod._get_video_v5_refiner() is None

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters" / "native_player"))
    import decode_standalone

    sig = inspect.signature(decode_standalone.decode_video_standalone)
    assert sig.parameters["use_refiner"].default is False
