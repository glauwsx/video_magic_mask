# How DaVinci Resolve's "Magic Mask" Actually Works — Research Notes

*Multi-source research compiled 2026-07-20 to ground the V5 design. Version
timeline: Magic Mask introduced in Resolve 17 (2021); object mode added in 18
Beta 2 (2022); "Magic Mask v2" shipped in Resolve 20 (2025); 20.1 brought v2 to
the Fusion page; Resolve 21 adds Render in Place.*

**TL;DR for this project:** Magic Mask is *prompted segmentation + tracking +
classical matte post-filtering* — **not** learned alpha matting. Its documented
weakness is exactly semi-transparent hair, motion blur, and temporal flicker.
Its control surface (Quality toggle, Consistency, In/Out Ratio choke, Clean
Black/White, add/subtract prompts) is a proven UX checklist worth cloning.
That's why V5 = clone the Matte Finesse controls **plus** add the learned
matting head Resolve doesn't have.

---

## 1. What Magic Mask does under the hood

- Official description: the palette "uses the DaVinci Neural Engine, guided by
  the user via a stroke-based interface, to automatically create detailed masks"
  — i.e., user-guided semantic/instance segmentation plus temporal propagation
  via tracking. ([Resolve 18.6 manual mirror](https://www.steakunderwater.com/VFXPedia/__man/Resolve18-6/DaVinciResolve18_Manual_files/part2840.htm))
- The "DaVinci Neural Engine" is a proprietary bundle of ML models; Blackmagic
  publishes **no architecture, training-data, or model details**.
  ([Vagon Neural Engine guide](https://vagon.io/blog/davinci-resolve-neural-engine-guide);
  [Y.M.Cinema](https://ymcinema.com/2021/03/18/watch-ai-based-magic-mask-utilizes-davinci-resolve-neural-engine/))
- On NVIDIA the Neural Engine compiles per-GPU optimized inference cached in a
  `TensorRT.cache` file; the workload is heavily GPU-bound.
  ([Blackmagic forum](https://forum.blackmagicdesign.com/viewtopic.php?f=21&t=204202))
- Propagation is explicit **tracking**, not per-frame independent inference:
  draw strokes (v1) or click points (v2) on a reference frame, then Track
  Forward/Reverse; the Fusion MagicMask node exposes Track Reverse/Forward,
  one-frame stepping, a Reference Time, per-stroke tracked ranges, and a disk
  cache. ([Fusion MagM node manual](https://www.steakunderwater.com/VFXPedia/__man/Resolve18-6/DaVinciResolve18_Manual_files/part2393.htm))
- **No Blackmagic patent on Magic Mask was found.** Functionally, v2's behavior
  (point prompts, unified person/object, occlusion recovery, tracked memory) is
  equivalent to SAM2-class point-prompted interactive video object segmentation
  — but no source confirms what model Blackmagic uses.

## 2. Soft alpha or hard segmentation? The hair verdict

- Output is a real alpha channel with non-binary values, but the softness comes
  largely from **post-processing (Matte Finesse blur/refine)**, not true
  per-pixel matting of semi-transparency.
  ([Creative Video Tips](https://creativevideotips.com/tutorials/refine-rendered-magic-mask-2-in-resolve-20))
- Consistent criticism across sources: Magic Mask "still struggles with
  semitransparent areas, especially around loose hair" — the motivation for
  pairing it with a real keyer.
  ([Mixing Light](https://mixinglight.com/color-grading-tutorials/chroma-keying-magic-mask-delta-keyer-davinci-resolve-part-2/))
- "Hair can still be tricky, motion blur confuses it, and low contrast scenes
  require more time fixing"; per-frame confidence swings cause visible
  **flicker/chatter** users must suppress with Clean Black/White + blur.
  ([davinciresolve21.com guide](https://davinciresolve21.com/blog/magic-mask);
  [Blackmagic forum](https://forum.blackmagicdesign.com/viewtopic.php?f=21&t=177253))
- VFX practitioners classify its mattes as "often lack[ing] precision for
  compositing" — good for grading masks and garbage mattes, not hero hair
  mattes. ([VFXStudy](https://vfxstudy.com/tutorials/magic-mask-fusion/))

## 3. User-facing controls (the UX checklist V5 clones)

**v1 palette (Resolve 17-19, Studio only):**
- Modes: **Person** (whole body), **Features** (face/hair/arms/shoes), **Object**.
- **Positive (blue) / negative (red) strokes**, live-editable stroke list.
- **Quality: Faster / Better.**
- **Matte Finesse**: Denoise (temporal), **In/Out Ratio** (choke/spread —
  slightly negative shrinks the mask to kill background halos), **Blur
  Radius**, **Clean Black** (remove background speckles), **Clean White** (fill
  subject holes). ([Tella](https://www.tella.com/definition/matte-finesse-controls);
  [FreeVisuals](https://www.freevisuals.net/post/davinci-resolve-magic-mask))
- Fusion node matte tab additionally: Filter type, Blur, **Erode/Dilate**,
  **Gamma**, **Threshold**, **Restore Fringe**, Invert, Post-Multiply.

**v2 palette (Resolve 20+)** ([JayAreTV](https://jayaretv.com/color/davinci-resolve-ai-magic-mask-2-explained/)):
click/point add/subtract + **paint brush** refinement; Quality toggle;
**Consistency** (smooths temporal edge jitter); Matte Finesse adds **Smart
Refine** ("improves the detail of edges (hair/fur)"); Invert and Mask Overlay
toggles; frame-by-frame and range tracking controls.

## 4. Magic Mask v2 (Resolve 20/20.1/21)

- Resolve 20 (NAB 2025): "updated for even more accurate tracking within a
  single mode, using points to select people, objects and regions, and paint
  tools to refine the selection… tracks the motion of a selected area, even
  around obstructions and in low quality clips."
  ([press release](https://creativecow.net/blackmagic-design-announces-davinci-resolve-20/))
- Key changes: person/object modes **unified**; strokes → **clicks/points**;
  better occlusion handling; **Consistency** control for temporal stability.
- Resolve 21 (2026): **Magic Mask Render in Place** — caches a tracked mask as
  a "traveling matte node" so grading stays realtime.
  ([Blackmagic What's New](https://www.blackmagicdesign.com/products/davinciresolve/whatsnew))
- Colorist reception: MM2 markedly better but v1 was "too twitchy" on real jobs
  — temporal stability was the pain point.
  ([Mixing Light MM2 review](https://mixinglight.com/color-grading-tutorials/ai-magic-mask-2-davinci-resolve/))

## 5. How pros work around its limits

- **Magic Mask as garbage/holdout matte + Delta Keyer for hair**: dilate/invert
  MM to focus the chroma keyer on soft edge and hair detail. MM alone can't
  pull semi-transparent hair. ([Mixing Light](https://mixinglight.com/color-grading-tutorials/chroma-keying-magic-mask-delta-keyer-davinci-resolve-part-2/))
- **Gate an HSL qualifier with MM** (intersect masks) so color keys only act
  inside the subject.
- **Export alpha to Fusion** and rebuild edges manually: bitmap-threshold a
  solid core matte, alpha curves to sculpt/de-flicker, edge-only blur, roto
  patches. ([Creative Video Tips](https://creativevideotips.com/tutorials/refine-rendered-magic-mask-2-in-resolve-20))
- Implication: Resolve has **no learned matting refinement** — hair is solved
  with classical keyers/roto layered on top. That's the gap V5's ViTMatte head
  targets.

## 6. Open-model landscape for guided video matting (2026)

| Model | Guidance | Output | License / weights | Notes |
|---|---|---|---|---|
| **RVM** (2021) | none (auto, human-only) | soft alpha, video | GPL-3.0 | Realtime, recurrent; **no user selection, person-bias** |
| **MODNet** (2022) | none | soft alpha, portrait | Apache-2.0 | Trimap-free but portrait-only; per-frame → flicker |
| **ViTMatte** (2024) | **trimap** | highest-quality image alpha | Code MIT; weights on HF ([hustvl](https://github.com/hustvl/ViTMatte)); training data has non-commercial origins ([issue #9](https://github.com/hustvl/ViTMatte/issues/9)) | Used in Nuke ports to "pull high-quality alphas from garbage mattes" — **V5's choice** (fits SAM2→trimap perfectly) |
| **Matte Anything** (2024) | clicks via SAM → auto trimap → ViTMatte | soft alpha, image | MIT repo | The blueprint V5 follows, image-level |
| **MatAnyone** (CVPR 2025) | first-frame seg mask | soft alpha, video, memory-propagated | **NTU S-Lab 1.0 (non-commercial)** | Region-adaptive memory; quality leader but license blocks bundling in an MIT tool |
| **MatAnyone 2** (CVPR 2026) | first-frame mask | video alpha, "avoids segmentation-like boundaries" | NTU S-Lab 1.0 | Current SOTA for guided video matting; same license problem |

**Conclusion for V5:** ViTMatte per-frame on an auto-trimap from the tracked
SAM2 mask is the best *permissive-ish* quality option that keeps user guidance;
MatAnyone(2) is the quality ceiling but non-commercial — offered as a future
optional adapter, never bundled (see FUTURE_WORK.md).
