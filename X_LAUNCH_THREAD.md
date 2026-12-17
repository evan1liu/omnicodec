# OmniCodec (`.omni`) — X Launch Thread Draft (`v1.0.0`)

> **Final Numbers Check:** Stamp final verified `OmniImage-V5.4`, `OmniAudio-V7`, and `OmniVideo` (`V5.2` / `V5.3`) 336-criterion numbers before posting.

---

### Tweet 1 — The Flagship Launch Demo (Attach `x_demo_videos/01_omnicodec_launch_demo.mp4`)

One file format (`.omni`).
One generalized end-to-end neural codec per modality (Images, Audio, Video).
Zero category splitters. Zero face or OCR detectors. Bit-exact Rust `rANS`.

We unfroze and trained our neural codecs with offline human perception & dense semantic teachers (`ColorVideoVDP`, `DeepGazeIII`, `DINOv2`), proving every gain on 336 forensic criteria, held-out human judges (`TOPIQ-FR-PIPAL`, `Meta Audiobox Aesthetics`), and live blind human tests across all 3 modalities (`10/10, p = 0.001` vs exact same-size WebP; strict 5s-pause blind 2AFC vs untouched Originals: **Audio `6/10` `.omni` (`p = 0.828` @ `6–11 kbps`)**, **Images `p = 0.055`**; single-stimulus Turing: **Images `13/30, p = 0.819`**, **Audio `12/20, p = 0.252`**, **Video `6/8, p = 0.145`**).

Open-source (MIT) & live to try: https://github.com/evan1liu/omnicodec

---

### Tweet 2 — How OmniCodec Works From First Principles (Attach `x_demo_videos/02_how_omnicodec_works_explainer.mp4`)

How do you actually beat hyperscale pretrained neural codecs on a single GPU without fooling yourself with circular metrics?

Full visual deep-dive (3Blue1Brown / Welch Labs style) from first principles:
- **Probability Rulers & Zero-Drift Rust `rANS`:** How prediction turns into bits, how an 8-slot integer state machine encodes/decodes bit-exact on every chip
- **Images (`OmniImage-V5.4`):** Unfreezing all `17.74M` `PULSE-L` weights + 64-bank `MetaPrior` with offline human/semantic teachers (`-5.14%` UNSEEN `TOPIQ`, `-5.35%` `JOD`, `-1.90%` `LPIPS`, `-1.86%` `PSNR` vs Stock MIT; `0.14–0.24s` encode, `15–25 ms` decode, zero VLM overhead at runtime)
- **Audio (`OmniAudio-V7`):** Mid/Side stereo cancellation + Adaptive RVQ + `23.18M` `BiHierAudioPriorV7` + Rust `rANS` (`23%–37%` smaller than raw MIT DAC -> `9.9–12.0 kbps` stereo, `8×–13×` smaller than Opus) + `0–6 kHz` 2-step Rectified Flow (`+0.081` unseen Audiobox PQ on `4/4` unseen songs)
- **Video (`OmniVideo-V5.2`):** `120.54M` `DCVC-UF HT-L` 8-frame motion-warped chunks (`4×–13×` smaller than H.264) + non-recursive `TemporalStaticLockRefinerV5.2` (`0.0 dB` 49-frame drift, `-35%` to `-86%` static shimmer)
- **Non-Circular Perceptual Verification:** Strict train/eval judge split, 336 forensic criteria, and post-training tunable quality dial (no retraining needed!)

---

### Tweet 3 — Try It Locally or Free on ZeroGPU

```bash
uv sync --python 3.11
uv run omni compress photo.heic -o photo.omni
uv run omni compress song.wav -o song.omni
uv run omni compress clip.mp4 -o clip.omni
uv run omni serve --port 8000
```

- GitHub (MIT) + Research Paper: https://github.com/evan1liu/omnicodec
- Live ZeroGPU Studio: https://huggingface.co/spaces/evan1liu/omnicodec-studio
- Weights & Cross-Device Runtimes (ONNX / WebGPU / CoreML): https://huggingface.co/evan1liu/omnicodec-weights
