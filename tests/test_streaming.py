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
    hdr = make_streaming_wav_header(44100, 2, total_samples=44100)
    assert len(hdr) == 44
    assert hdr[:4] == b"RIFF"
    assert hdr[8:12] == b"WAVE"
    # Verify Python's stdlib wave module parses header + 1 second of PCM cleanly!
    pcm = np.zeros((44100, 2), dtype="<i2").tobytes()
    with wave.open(io.BytesIO(hdr + pcm), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 44100
        assert wf.getnframes() == 44100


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
        model_id="omni-video-dcvc-uf-htl+omni-image-v3+omni-audio-v3",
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
    # Verify get_audio_stream_info + iter_decode_audio_chunks start/end slicing without needing GPU weights!
    sr = 44100
    fake_wav = np.sin(2.0 * np.pi * 440.0 * np.arange(sr * 6, dtype=np.float32) / sr).astype(np.float32)

    def _fake_decode(container, max_seconds=None):
        if max_seconds is not None:
            return fake_wav[: int(sr * max_seconds)], sr
        return fake_wav, sr

    import omnicodec.codecs.audio as aud_mod

    monkeypatch.setattr(aud_mod, "decode_audio_container", _fake_decode)
    cont = OmniContainer(
        header=OmniHeader(
            route=OmniRoute.AUDIO_MUSIC,
            quality=32,
            sample_rate=sr,
            channels=1,
            duration_ms=6000,
            original_size_bytes=529200,
            original_format="wav",
            model_id="dac44k",
            extra={"codec": "dac_44khz", "target_sr": sr, "channels": 1, "orig_samples": sr * 6},
        )
    )
    cont.add_chunk(ChunkType.AUDIO_TOKENS, b"dummy", compress=False)

    info = get_audio_stream_info(cont)
    assert info["kind"] == "audio"
    assert info["duration_sec"] == 6.0

    chunks = list(iter_decode_audio_chunks(cont, start_sec=2.0, end_sec=5.0, chunk_sec=1.0))
    assert len(chunks) == 3
    total_samps = sum(len(c[0]) for c in chunks)
    assert total_samps == sr * 3
