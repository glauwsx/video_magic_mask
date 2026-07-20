# Future Work & Roadmap

This document outlines potential future enhancements, architectural upgrades, and experimental features for the **Video Object Masking Toolkit**. These directions aim to push the boundaries of what is possible with local, Apple Silicon-optimized VFX workflows.

---

## 1. 🖌️ Advanced Alpha Matting & Edge Refinement — ✅ SHIPPED IN V5
~~Currently, SAM 2 outputs a "hard edge" binary mask.~~ **Done**: V5 chains
ViTMatte after SAM 2 (auto-trimap from erode/dilate of the tracked mask) with a
DaVinci-style Matte Finesse control panel (EDGE WIDTH, IN/OUT RATIO, CLEAN
BLACK/WHITE, BLUR, CONSISTENCY) and a live green-screen/alpha preview. See
`docs/davinci_magic_mask_research.md` for the research that shaped it.

**Remaining upgrades on this axis:**
*   **MatAnyone / MatAnyone 2 adapter** (CVPR 2025/2026): memory-based *video*
    matting conditioned on the first-frame mask — the current quality ceiling
    for guided video matting and a natural drop-in above per-frame ViTMatte.
    ⚠️ NTU S-Lab License 1.0 (**non-commercial**), so it can only ever be an
    optional, user-installed adapter — never bundled with this MIT tool.
*   **Trimap from SAM2 logits**: derive the unknown band from mask-probability
    uncertainty instead of a fixed-radius morphology band.
*   **Edge-only inference**: run ViTMatte on bounding tiles around the trimap
    band instead of the whole frame (~3-5x matte speedup on 4K).

## 2. 🪄 Generative Object Removal (Inpainting)
Masking is often the first step to object removal. 
*   **Proposed Integration**: Incorporate an open-source video inpainting model (like `ProPainter` or a localized `Stable Diffusion Video` node).
*   **Goal**: Allow users to not only mask an object but click a "Remove Object" button, automatically filling in the background behind the masked object seamlessly across frames.

## 3. 🎬 Professional Post-Production Export Pipelines
Currently, masks are exported as standard video files (with alpha) or PNG sequences.
*   **Proposed Integration**: 
    *   **ProRes 4444**: Direct export to Apple ProRes 4444 for lossless alpha channel integration.
    *   **NLE Integration**: Export Final Cut Pro XML or DaVinci Resolve EDL files.
    *   **EXR Sequences**: Support for multi-layer OpenEXR sequences commonly used in Nuke and professional VFX pipelines.

## 4. 🎭 Multi-Object Tracking & Instance Management
While the current UI handles primary subjects well, managing multiple, interacting subjects can be complex.
*   **Proposed Integration**: Implement a robust Multi-Object Tracking (MOT) algorithm (like `ByteTrack` or `BoT-SORT`) on top of YOLOv8.
*   **Goal**: Assign persistent ID tags to different objects in the scene. Allow the user to track 5 different actors simultaneously and export them as 5 separate, isolated mask layers in a single pass.

## 5. 🗣️ Multimodal & Audio-Driven Segmentation
SAM 2 natively supports text prompts and other modalities. 
*   **Proposed Integration**: 
    *   **Text-to-Mask**: Integrate a lightweight CLIP or GroundingDINO model to allow users to type: *"Track the red car"* or *"Select the person wearing a hat"*.
    *   **Audio-to-Mask**: Use spatial audio analysis to segment "the person who is currently speaking" automatically.

## 6. 🌐 Distributed & Remote Rendering Node
For users with a lightweight MacBook Air (M1) but a powerful desktop Mac Studio on their local network.
*   **Proposed Integration**: Split the architecture into a lightweight Frontend GUI and a Headless GPU Backend.
*   **Goal**: Allow the GUI to run instantly on a weak laptop, while transparently sending inference API calls to the desktop machine for heavy CoreML computation, achieving zero-latency interaction over a local WiFi network.

---

*Contributions, PRs, and experimental forks exploring these directions are highly welcome!*
