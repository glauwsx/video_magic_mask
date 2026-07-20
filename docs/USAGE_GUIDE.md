# Magic Mask Studio — Full Usage Guide

*A step-by-step walkthrough of the V5 GUI, the Matte Finesse tuning workflow,
and a troubleshooting section. For a quick overview see the
[README](../README.md); 中文版說明請見 [README.zh-TW.md](../README.zh-TW.md).*

---

## 1. The workspace at a glance

![Workspace](images/v5_workspace.png)

| Area | What it does |
|---|---|
| **Viewport** (left, 960×540) | The video with mask overlays. Magenta = current mask; cyan boxes appear in AUTO mode. |
| **Right rail** | Four sections top-to-bottom: TOOLS, TRACK, MATTE FINESSE, OUTPUT. Status badges top-right: `MPS` (GPU active), `CML` (CoreML encoder), `VIT` (ViTMatte loaded). |
| **Bottom deck** | Transport (play/step + frame counter), the timeline, and the progress row. |

Timeline color language: **cyan band** = frames with tracked masks,
**magenta ticks** = your composed keyframes, **amber brackets** = IN/OUT range,
white line = playhead. Click or drag anywhere on the timeline to scrub.

## 2. Step-by-step workflow

### Step 1 — Load footage
Click **IMPORT VIDEO FILE** and pick a clip (`original/` is the suggested
folder). First load extracts a 960×540 proxy of every frame into
`temp_frames/` — a progress bar tracks it; subsequent loads of the same clip
are instant.

### Step 2 — Compose a keyframe
Scrub (`,` / `.`, timeline, or `P`) to a frame where the target is clearly
visible, then combine the two tools:

* **AUTO** — hover the target; the YOLO instance under the cursor lights up
  cyan. **Left-click adds** it to the mask, **right-click removes** it. Zero
  lag: no SAM call happens on click.
* **BRUSH** — paint what YOLO can't see (left-drag adds, right-drag erases,
  wheel resizes).
* **Loupe** — press `Z` anytime (any mode) for a cursor-following magnifier
  (2x/3x/5x); in BRUSH mode it also shows the scaled brush ring.

The composed frame becomes a **keyframe** (magenta tick on the timeline).

### Step 3 — Track
Press `SPACE` (or **RUN TRACK**). SAM 2 receives your composed mask as a mask
prompt and propagates it across the IN⇄OUT range, both directions.

* **Stride** (`S`, 1-4): 1 = SAM on every frame (best), N = SAM every Nth
  frame + optical-flow fill between (≈N× faster).
* **Fixing drift**: scrub to where it went wrong, recompose with AUTO/BRUSH,
  `SPACE` again — only `(earliest edit − 5) → OUT` re-tracks (incremental).
* **Lost-target detection**: if the mask collapses or SAM reports "object
  gone", tracking flags it and the playhead jumps to the first bad frame.

### Step 4 — Tune the matte (Matte Finesse)

![Matte preview](images/v5_matte_preview.png)

Press **`M`** to open the live preview — this is where the sliders become
visible: first press = **green-screen comp**, second = **raw alpha**
(white keep / black drop / gray semi-transparent), third = off. The preview
recomputes ~1 s after you release a slider. Press **`Z`** while previewing to
magnify the edge under the cursor (2x/3x/5x loupe) — the fastest way to judge
hair/blur quality up close.

Tune by symptom:

| Symptom in the preview | Slider to move |
|---|---|
| Background color halo / fringe around the edge | **IN/OUT RATIO** negative (−2…−4 is typical) |
| Hair / motion blur clipped off hard | **EDGE WIDTH** up (wider matting band) |
| Edge grabs background junk | **EDGE WIDTH** down |
| Gray speckles floating in the background | **CLEAN BLACK** up |
| Semi-transparent holes inside the subject | **CLEAN WHITE** down |
| Edge looks aliased / too crisp | **BLUR** up slightly |
| Exported matte flickers frame-to-frame | **CONSISTENCY** up (export-only; the single-frame preview can't show it) |

**VITMATTE ON/OFF** switches the engine: ON = learned matting (soft
hair/blur, ~0.7 s/frame at export), OFF = classic guided filter (instant,
hard edges; EDGE WIDTH and CONSISTENCY become inert). If the badge shows
`VITMATTE ERR`, see Troubleshooting.

Defaults are sensible — the most common adjustment is just a small negative
IN/OUT RATIO.

### Step 5 — Export
Set `I` / `O`, press `ENTER`. What lands in `masked/` is controlled by the
two cycle buttons at the top of the OUTPUT section:

**Format button** (`FMT MP4` → `FMT PRORES` → `FMT PNG16`) — the matte
container:

| Format | Output | Notes |
|---|---|---|
| MP4 *(default)* | `matte_<clip>.mp4`, 8-bit grayscale | Universal luma matte / alpha source; lossy |
| ProRes 4444 | `rgba_<clip>.mov` — **one** 10-bit file, RGB = source frame, alpha = matte | The professional deliverable: import into Resolve/Premiere/AE/Nuke with embedded alpha, no separate matte needed. Needs `ffmpeg` on PATH (`brew install ffmpeg`); if missing, the export warns and falls back to MP4 |
| PNG 16-bit | `<clip>_matte/00000.png…` lossless grayscale sequence | File names = source frame numbers; ideal for Nuke/Fusion and maximum-precision grading |

**Outputs button** (`MATTE+COMP` → `MATTE ONLY` → `COMP ONLY`) — whether each
export also writes `comp_<clip>.mp4`, the green-screen composite for
eyeballing edge quality (always 8-bit MP4 regardless of the format button).

Every output is full source resolution and frame-aligned with the source
(transparent/black outside IN⇄OUT). First ViTMatte export downloads ~100 MB
of weights (one-time, cached).

## 3. Configuration constants worth knowing

All at the top of `scripts/sam2_magic_mask.py`:

| Constant | Default | Meaning |
|---|---|---|
| `SAM2_CHECKPOINT` / `SAM2_CONFIG` | tiny | Model size — see "Switching models" below |
| `SAM2_IMAGE_SIZE` | 1024 | SAM's working resolution: the main speed⇄quality dial |
| `PROPAGATION_STRIDE` | 2 | Startup stride (S key changes it live) |
| `MATTE_MODEL_ID` | vitmatte-small | Hugging Face id of the matting model |
| `MATTE_MAX_SIDE` | 1024 | Matting resolution cap — raise for finer hair, linear cost |
| `MATTE_DEFAULTS` | … | Startup values of the six sliders |
| `EXPORT_FORMAT` | "mp4" | Startup matte format: `"mp4"` / `"prores4444"` / `"png_seq"` (the OUTPUT format button cycles it live) |
| `EXPORT_OUTPUTS` | "both" | Startup output selection: `"both"` / `"matte"` / `"green"` (green-screen comp only) |
| `USE_COREML_ENCODER` | True | CoreML-accelerated SAM encoder (auto-fallback) |

### Switching models (Tiny → Large, SAM 2 → SAM 2.1)

The vendored `sam2/` package ships configs for **both generations and all four
sizes** (`sam2_hiera_{t,s,b+,l}.yaml` and `configs/sam2.1/sam2.1_hiera_*.yaml`).
Pick one by editing the two constants, e.g. SAM 2.1 Large:

```python
SAM2_CHECKPOINT = "models/sam2.1_hiera_large.pt"
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
```

Download the matching checkpoint into `models/` (URLs in
`sam2/checkpoints/download_ckpts.sh` — the 2.1 checkpoints live under
`.../092824/sam2.1_hiera_*.pt`; the built-in auto-download only covers the
default tiny). After changing the model, re-run
`scripts/export_coreml.py --eval` if you use the CoreML encoder — the
mlpackage is model-specific.

## 4. Troubleshooting

| Problem | Cause / fix |
|---|---|
| `VITMATTE ERR` badge / "ViTMatte unavailable" | `transformers` not installed (`./venv/bin/python -m pip install transformers`) or no network for the first ~100 MB download. The tool keeps working on the guided-filter path meanwhile. |
| SSL certificate error on first model download | macOS Python without certs. The downloader retries once unverified and prints the permanent fix: run `/Applications/Python*/Install Certificates.command`. |
| "ffmpeg not found" when exporting ProRes 4444 | The ProRes path pipes frames to the external `ffmpeg` binary. Install it (`brew install ffmpeg`) and re-export; until then the tool automatically falls back to the 8-bit MP4 matte. |
| Keyboard shortcuts do nothing / GUI freezes on keypress | Non-ASCII input method active. `setup.sh` compiles a helper that auto-switches to English on launch; make sure it ran (`scripts/select_english_input` exists). |
| Tracking very slow | Check stride (`S`), consider `SAM2_IMAGE_SIZE = 768`, make sure the CoreML encoder is active (`CML` badge green; generate it with `scripts/export_coreml.py`). |
| GPU memory pressure on long clips | Keep `OFFLOAD_VIDEO_TO_CPU = True` (default). Long 4K exports also benefit from closing other GPU apps. |
| Mask flickers between frames in the export | Raise **CONSISTENCY**; also try stride 1 for the final track. |
| A frame outside IN/OUT won't track/export | By design — prompts and masks outside the amber brackets are ignored; move `I`/`O` first. |
| Preview says "No mask on this frame" | The current frame has no mask yet — track first, or compose one with AUTO/BRUSH. |

## 5. File map

```
video_magic_mask/
├── scripts/sam2_magic_mask.py      # the GUI (V5)
├── scripts/export_coreml.py        # CoreML encoder compiler (+ parity bench)
├── scripts/process_video_yolo_seg_flow.py  # headless batch CLI
├── original/        # put source clips here
├── models/          # auto-downloaded weights + mlpackage
├── temp_frames/     # 540p proxy cache (regenerable)
├── masked/          # exports land here
├── archive/         # v1-v4 of the GUI, kept for reference
├── docs/            # this guide, research notes, screenshots
└── sam2/            # vendored SAM 2 package (Apache 2.0, Meta)
```
