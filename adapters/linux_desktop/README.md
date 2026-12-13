# OmniCodec V4 Linux Desktop Adapter (`adapters/linux_desktop/`)

Native freedesktop.org integration so `.omni` files work seamlessly across **GNOME (Nautilus)**, **KDE Plasma (Dolphin)**, **XFCE (Thunar)**, **MATE (Caja)**, and **Wayland/X11** desktops — with **zero Python**, **zero PyTorch**, and **zero VLM on decode**.

## Pure 2026 V4 System-1 Decode Stack
- **Image (`OMV4`)**: Microsoft CVPR 2026 `DCVC-UF-Intra` (`image_base_decoder`) + Sparse `8x` detail residual (`image_res8_decoder`) + Universal Zero-Drift Rust rANS
- **Audio (`OA4\x01`)**: April 2026 OpenMOSS `MOSS-Audio-Tokenizer-v2` (48 kHz Native Stereo, 12.5 Hz, 32-layer RLFQ, 80 ms streaming) + `audio_v4_predictor` + Zero-Drift Rust rANS
- **Video**: Microsoft CVPR 2026 `DCVC-UF HT-L` (120.54M, `video_dcvc_uf_decoder`) + `v2` zero-drift rANS + ~2s GOP streaming seek
- **Hardware Acceleration**: ONNX Runtime CUDA / ROCm / XNNPACK / CPU Execution Providers via `libonnxruntime.so`

## Files Included
- `omnicodec-mime.xml` — Shared MIME-info registration (`application/vnd.omnicodec.omni`, `*.omni` glob + `OMNI` magic bytes)
- `omni.thumbnailer` — Freedesktop thumbnailer entry for GNOME/XFCE/KDE file managers
- `omni-thumbnailer` — Native thumbnail generator backed by Rust `omni_decode` (and optional `omni-render` ONNX decoder)
- `omni-viewer.desktop` — Freedesktop `.desktop` file association launcher
- `install_linux.sh` — One-command `--user` or `--system` installer & `--uninstall` cleaner

## Install (Per-User, No Root Required)
```bash
./adapters/linux_desktop/install_linux.sh --user
```

## Install (System-Wide)
```bash
sudo ./adapters/linux_desktop/install_linux.sh --system
```

## Verify
```bash
xdg-mime query filetype sample.omni   # -> application/vnd.omnicodec.omni
omni_decode inspect sample.omni --json
```
