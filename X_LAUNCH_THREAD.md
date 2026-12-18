# OmniCodec (`.omni`) — X Launch Thread Draft (`v1.0.0`)

> **Final Numbers Check:** Stamp final verified `OmniImage-V5.4`, `OmniAudio-V7`, and `OmniVideo` (`V5.2` / `V5.3`) 336-criterion numbers before posting.

---

### Tweet 1 — The Flagship Launch Demo (Attach `x_demo_videos/01_omnicodec_launch_demo.mp4`)

One file format (`.omni`).
One generalized end-to-end neural codec per modality (Images, Audio, Video).
Zero category splitters. Zero face or OCR detectors. Bit-exact Rust `rANS`.

We unfroze and trained our neural codecs with offline human perception & dense semantic teachers (`ColorVideoVDP`, `DeepGazeIII`, `DINOv2`), proving every gain on 336 forensic criteria, held-out human judges (`TOPIQ-FR-PIPAL`, `Meta Audiobox Aesthetics`), and live blind human tests across all 3 modalities (`10/10, p = 0.001` vs exact same-size WebP; strict 5s-pause blind 2AFC vs untouched Originals: **Audio exact `10/20` parity (`p = 0.588` @ `5.7–10.8 kbps`, `6/7` Clean Voice wins)**, **HD Video+Audio `p = 0.145`**; single-stimulus Turing: **Images `22/40, p = 0.318`**, **Audio `12/20, p = 0.252`**, **HD Video+Audio `4/8 (50%), p = 0.637`**).

Open-source (MIT) & live to try: https://github.com/evan1liu/omnicodec

---

### Tweet 2 — How Small Can a File Get? (Attach `x_demo_videos/02_how_omnicodec_works_explainer.mp4`)

As SSD prices and cloud bills keep climbing, how small can you actually shrink a photo, song, or video without a human being able to tell the difference?

A 10-minute visual explainer built from first principles (inspired by 3Blue1Brown & Welch Labs):
- **Two Walls:** Why exact lossless compression (PNG/FLAC) hits a ~2× wall on camera sensor noise, and why fixed-block lossy formats (JPEG/WebP/MP3/H.264) hit a blocky ceiling
- **Claude Shannon (1948):** One head-calculable 4-symbol example (`2.00 → 1.75 bits`) showing why *compression = prediction*, plus modern range coding (`rANS`) in one clean idea
- **Inside a `.omni` File:** Exactly what travels inside the file (compact compressed bits + tiny HDR/EXIF/Display P3 header—no pixels, no model weights) and how the decoder reconstructs it back on a real stock portrait (`2.8 MB → 139 KB`)
- **Giants, Flaws, Fixes (All 3 Modalities):** Starting from open pretrained models (`PULSE-L`, `DAC-44k`, `DCVC-UF HT-L`), pinpointing where each actually breaks, and how our unfrozen end-to-end fixes (`OmniImage-V5.4`, `OmniAudio-V7`, `OmniVideo-V5.2`) solve them—verified on independent held-out judges (`TOPIQ-FR-PIPAL`, `Meta Audiobox Aesthetics`)
- **Do the Math Yourself:** Four compounding multipliers explaining `15×–25×` vs JPEG, `130×–160×` vs WAV (`8×–13×` vs Opus), and `4×–13×` vs H.264—plus a live public blind test so you can judge with your own eyes and ears.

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
