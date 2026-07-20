# Magic Mask Studio — Video Object Masking & Alpha Matting Toolkit

English | **[繁體中文](README.zh-TW.md)**

A high-performance, **fully local** VFX rotoscoping toolkit optimized for Apple
Silicon Macs (M1-M4). It combines **SAM 2** video tracking, **YOLOv8-seg**
instant selection, a **ViTMatte** learned alpha-matting head, and **CoreML GPU
acceleration** into a free, fast, private alternative to DaVinci Resolve's
"Magic Mask" — with one trick Resolve doesn't have: a real per-pixel matting
model on the export path.

![Matte preview](docs/images/v5_matte_preview.png)

## Why V5 exists (and how it differs from DaVinci's Magic Mask)

We researched how Magic Mask actually works
([full notes](docs/davinci_magic_mask_research.md)). Short version: it is
*prompted segmentation + tracking + classical matte post-processing* — *not*
learned matting — and its documented weak spots are hair, motion blur, and
temporal flicker. So V5 does two things:

1. **Clones the proven "Matte Finesse" control surface** colorists already
   know: `EDGE WIDTH`, `IN/OUT RATIO` (choke/spread), `CLEAN BLACK`,
   `CLEAN WHITE`, `BLUR`, `CONSISTENCY` (temporal stabilizer) — all live
   sliders.
2. **Adds the learned matting head Resolve lacks**: the tracked SAM 2 mask is
   auto-converted to a trimap (erode/dilate band) and
   **ViTMatte** predicts true per-pixel alpha inside the uncertainty band, so
   soft fabric edges, motion blur, and stray hair land in the matte instead of
   a hard cutout. A GPU guided filter then snaps the alpha to the
   full-resolution frame.

| | DaVinci Magic Mask | Magic Mask Studio V5 |
|---|---|---|
| Selection | clicks / strokes | YOLO instance click + brush |
| Tracking | Neural Engine tracker | SAM 2 video propagation |
| Edge alpha | segmentation + blur/choke | segmentation + **ViTMatte matting** + guided filter |
| Matte controls | Matte Finesse palette | same control set, live sliders |
| Temporal stability | Consistency control | Consistency (flow-warped EMA) |
| Runs | Resolve Studio (paid) | 100% local, free, MIT |

## 🌟 Feature Overview

### Magic Mask Studio (interactive GUI) — `scripts/sam2_magic_mask.py`

![Workspace](docs/images/v5_auto_tool.png)

* **0-latency YOLO instance click (`AUTO`)** — hover highlights the instance
  under the cursor; left-click merges it into the mask, right-click carves it
  out. No SAM call per click.
* **Precision brush (`BRUSH`)** with a cursor-following **zoom loupe**
  (`Z` cycles 1x/2x/3x/5x) for pixel-perfect edges.
* **Pure-SAM propagation** — your composed mask is fed to SAM 2 as a mask
  prompt at `SPACE`; SAM 2 tracks it across the IN⇄OUT range.
* **Incremental re-track** — after the first track, `SPACE` re-runs only from
  `(earliest edited frame − 5)` forward. A fix near the end of a 1000-frame
  shot takes seconds, not minutes.
* **Lost-target auto-detection** — mask area + SAM 2's own object score are
  monitored during propagation; on a suspected loss the playhead jumps to the
  first bad frame for you to fix.
* **Matte Finesse panel** — the six DaVinci-style sliders above, applied at
  export and in the live preview.
* **Live matte preview (`M`)** — cycles green-screen comp → raw alpha → off,
  so you can tune sliders before committing to an export.
* **HUD-style workspace** — 1280×720 canvas: 960×540 viewport, right tool
  rail, bottom timeline deck with keyframe/coverage/IN-OUT marks.

### Exports (full source resolution, frame-aligned)

Three matte formats, cycled live with the OUTPUT ▸ format button
(startup default: `EXPORT_FORMAT`):

* **MP4** (default) — `masked/matte_<clip>.mp4`, 8-bit grayscale soft-alpha
  matte. Universal, but lossy.
* **ProRes 4444** — `masked/rgba_<clip>.mov`, one compositing-ready 10-bit
  file: RGB = the untouched source frame, alpha = the matte. Drop it straight
  into Resolve / Premiere / AE / Nuke. Requires the `ffmpeg` binary on PATH
  (`brew install ffmpeg`); if it's missing the export falls back to MP4 with
  a notice — never a crash.
* **PNG 16-bit** — `masked/<clip>_matte/%05d.png`, lossless 16-bit grayscale
  sequence, file names = source frame numbers.

A second OUTPUT button (`EXPORT_OUTPUTS`) picks what gets written each
export: the matte, the green-screen comp preview
(`masked/comp_<clip>.mp4`, always 8-bit MP4), or both.

* Every output is frame-aligned with the source — transparent/black outside
  IN⇄OUT.
* Engine: ViTMatte when available, otherwise it transparently falls back to
  the classic guided-filter matte (all sliders except `EDGE WIDTH` /
  `CONSISTENCY` still apply).

### Automatic batch CLI — `scripts/process_video_yolo_seg_flow.py`

Headless YOLOv8-seg per-frame masking with optical-flow temporal smoothing and
GPU guided-filter upscaling — for quick garbage mattes without the GUI.

## ⚡ Performance & CoreML Acceleration

At 1024×1024 the SAM 2 image encoder dominates per-frame cost. This toolkit
can run that encoder as a compiled **CoreML** model:

* **1.52× end-to-end speedup** (0.79 → 1.20 it/s) with the fp16 CoreML encoder
  on `CPU_AND_GPU` plus fp16 autocast — at ≥0.9948 per-frame mask IoU vs the
  bf16 reference.
* **Parity**: 0.99998 cosine similarity vs PyTorch fp32.
* **The Apple ANE compiler bug, solved & documented**: the ANE mis-executes
  SAM 2's fused 4096-token attention (similarity 0.57). Exporting that
  attention in exact 1024-query chunks restores ANE correctness to 0.9999 —
  but a ~4-minute uncached ANE compile on *every* load keeps the GPU path the
  default. Full story in [RESULTS.md](RESULTS.md).
* **ViTMatte cost**: ~0.7 s/frame at the default 1024-px cap on an
  Apple-Silicon GPU, only inside the IN⇄OUT range. Raise `MATTE_MAX_SIDE` for
  finer hair at a linear cost.

## 📦 Installation

```bash
git clone <this-repo> && cd video_magic_mask
chmod +x setup.sh
./setup.sh
```

The installer creates `venv/`, installs `requirements.txt` (torch,
ultralytics, opencv, transformers, coremltools…), installs the vendored
`sam2/` in editable mode, compiles the macOS input-switcher helper, and
creates the runtime folders (`original/`, `models/`, `masked/`,
`temp_frames/`).

Model weights auto-download on first run: SAM 2 tiny + YOLOv8m-seg at startup
(~200 MB into `models/`), ViTMatte on first matte use (~100 MB into the
Hugging Face cache).

## 🚀 Quick Start

1. Drop your footage into `original/`.
2. *(Recommended)* compile the CoreML encoder once:
   `./venv/bin/python scripts/export_coreml.py --eval`
3. Launch: double-click `Start_Magic_Mask.command`, or
   `./venv/bin/python scripts/sam2_magic_mask.py`

### Suggested workflow

1. **Scrub** (`,` / `.` / timeline / `P`) to a frame where the target is clear.
2. **Select** — `AUTO` tool: hover until the instance lights up, left-click to
   add (right-click removes). `BRUSH` tool paints what YOLO misses (`Z` loupe
   for edges).
3. **Track** — press `SPACE`. Watch the timeline fill; if the target gets
   lost, the playhead auto-jumps to the first bad frame — fix and `SPACE`
   again (only the tail re-tracks).
4. **Tune the matte** — press `M` for the green-screen preview and adjust the
   Matte Finesse sliders. `IN/OUT RATIO` slightly negative chokes halos;
   `CLEAN BLACK/WHITE` kill speckles; `CONSISTENCY` suppresses flicker.
5. **Export** — set `I`/`O`, press `ENTER`. Matte + comp land in `masked/`.

**📖 Full tutorial (symptom-based slider guide + troubleshooting):
[docs/USAGE_GUIDE.md](docs/USAGE_GUIDE.md)**

## 🎮 Cheat Sheet

| Key / Mouse | Context | Action |
| :--- | :--- | :--- |
| `Tab` | — | Toggle tool AUTO ⇄ BRUSH |
| `Left/Right-click` | AUTO | Add / remove the YOLO instance under the cursor |
| `Left/Right-drag` | BRUSH | Paint / erase mask |
| Wheel or `[` `]` | BRUSH | Brush size |
| `Z` | — | Loupe zoom 1x→2x→3x→5x (works in every mode, incl. matte preview) |
| `M` | — | Matte preview: off → comp → alpha |
| Sliders (mouse) | — | Matte Finesse: edge width, in/out ratio, clean black/white, blur, consistency |
| `I` / `O` | — | Set IN / OUT at the playhead |
| `Space` | — | Run / re-run SAM 2 tracking (incremental when possible) |
| `S` | — | Keyframe stride 1→2→3→4 (speed vs quality) |
| `C` | — | Clear edits on the current frame |
| `,` / `.` | — | Step one frame |
| `P` | — | Play / pause |
| `Enter` | — | Export matte (+ comp preview) |
| `R` | — | Reset all masks (careful) |
| `Esc` | — | Quit |

## 🧠 Model Selection (Tiny vs Large)

The default **SAM 2 Tiny** keeps the GUI smooth on base M-series Macs. On an
M3-Max-class machine, switch to Large for the best mask quality by editing the
constants near the top of the scripts:

* `scripts/sam2_magic_mask.py`: `SAM2_CHECKPOINT = "models/sam2_l.pt"`,
  `SAM2_CONFIG = "sam2_hiera_l.yaml"`
* `scripts/export_coreml.py`: same two constants, then re-run the export.

Missing weights auto-download. `MATTE_MODEL_ID` / `MATTE_MAX_SIDE` in
`sam2_magic_mask.py` control the matting head the same way.

## ⚙️ Batch Mode (CLI)

```bash
./venv/bin/python scripts/process_video_yolo_seg_flow.py \
    --video-path original/my_clip.mp4 \
    --classes 0,28 --conf 0.15 --alpha 0.70
```
*(COCO ids: `0` person, `24` backpack, `26` handbag, `28` suitcase)*

## 📝 License

The toolkit code is **MIT** (see [LICENSE](LICENSE)). Third-party components
keep their own licenses:

* **SAM 2** (vendored in `sam2/`): Apache 2.0, © Meta.
* **Ultralytics YOLOv8** (library + weights): **AGPL-3.0** — fine for personal
  / open-source use; commercial products may need an Ultralytics license.
* **ViTMatte** weights (`hustvl/vitmatte-small-composition-1k`): code MIT, but
  trained on datasets with non-commercial origins — commercial users should
  verify, or flip `matte_enabled` off to stay on the guided-filter path.
