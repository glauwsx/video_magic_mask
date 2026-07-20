# Handoff brief: faster SAM 2 tracking on Apple Silicon (ANE / CoreML)

> 📁 **Historical dev note.** Script names `sam2_magic_mask_v2/v3.py` refer to
> `archive/`; the current GUI is `scripts/sam2_magic_mask.py`.

> ✅ **RESOLVED 2026-07-19 (Fable) — see `RESULTS.md` § "Milestone 1.5 — Resolution".**
> Short version: the tradeoff below was a false dichotomy — the fp16 CoreML encoder
> executed on **CPU_AND_GPU** (a never-tested cell) is exact (fpn2 cosine 0.99998),
> loads in ~2 s, and ships default-on in v3. The ANE 0.574 failure was **proven to
> be the ANE's fused-SDPA kernel at 4096 tokens** (not fp16 accumulation): splitting
> those queries into exact 1024-row chunks — a mathematical no-op — flips ANE fpn2
> to 0.9999 at 143 ms, and that chunked graph is now the default export (GPU cost
> ~1%). The ~4-min ANE compile is real and genuinely uncacheable on this OS, which
> keeps the ANE a non-default; it is irrelevant on the GPU path. Bonus findings:
> the 825 ms MPS baseline was polluted — likely thermal throttling (clean: 278 ms),
> bf16 is the slowest autocast dtype on this GPU (fp16 is 1.31× faster), and
> CoreML-encoder + fp16-autocast measures **1.52× end-to-end** with mask IoU
> ≥ 0.9949 vs baseline. The brief below is kept as the original problem statement.

> **Read this cold — it is self-contained.** It hands you a real, measured problem
> with a hard tradeoff. A first pass (Opus) got the CoreML/ANE path working and 4×
> faster, but hit two blockers it could not cleanly solve. **Your job: find a better
> and/or faster solution than what's below** — either crack the blockers, or beat the
> whole approach with something smarter.

---

## 1. The mission

This project reimplements DaVinci Resolve's "Magic Mask": it masks objects out of
video footage using **SAM 2 (tiny)** for video tracking + **YOLOv8-seg** for
detection, on **Apple Silicon / PyTorch MPS**. DaVinci is fast because it uses
**ANE-optimized** models; PyTorch MPS uses only the GPU and leaves the **Apple Neural
Engine (ANE) idle**.

Goal: **make per-frame SAM 2 tracking faster by putting the heavy compute on the
ANE** (via CoreML), without breaking mask quality or the interactive tool.

**Concrete target to beat:** the SAM 2 image encoder currently costs **~825 ms/frame**
on MPS (bf16). The ANE runs it in **~195 ms (4.2× faster)** — *but with broken output
and a 9-minute load*. Deliver a path that is both **fast AND correct AND loads
quickly**, or a fundamentally better approach.

---

## 2. Environment & how to run

- macOS 26.5.2, Apple Silicon. Python 3.12.6 in `./venv`. **Run from project root**:
  `./venv/bin/python scripts/<file>.py` (note: the venv's `pip` shebang is broken
  because the project was moved off an external SSD — use `./venv/bin/python -m pip`).
- torch 2.13.0, torchvision 0.28.0, ultralytics 8.4.100, **coremltools 9.0**.
  ⚠️ **torch 2.13 is newer than coremltools 9.0's tested max (2.7.0)** — this may
  matter (see §6).
- SAM 2 is vendored + installed editable in `./sam2`. Models in `./models`
  (`sam2_t.pt`, `yolov8m-seg.pt`). 1440 test frames in
  `temp_frames/DJI_20260225112501_0164_D_540p/`.
- Key existing scripts: `scripts/sam2_magic_mask_v2.py` (current GUI, the baseline),
  `scripts/sam2_magic_mask_v3.py` (v2 + the experimental CoreML flag, **default off**),
  `scripts/export_coreml.py` (regenerates the CoreML models; `--eval` runs
  parity+benchmark; `--precision {fp16,fp32,mixed}`).

Reproduce everything below with:
```bash
./venv/bin/python scripts/export_coreml.py --precision fp16 --eval   # the 4x-but-broken path
./venv/bin/python scripts/export_coreml.py --precision fp32 --eval   # bit-exact but slow
```

---

## 3. The pipeline and where the cost is

SAM 2's video predictor is a per-frame pipeline:
1. **Image encoder** (Hiera backbone + FPN neck) — *dominant cost, runs every frame*.
2. Prompt encoder + mask decoder (SAM head).
3. Memory encoder + memory attention (temporal / cross-frame).

Only **stage 1** was targeted (static, fixed-shape vision backbone — the ANE-friendly
part). Stages 2–3 have dynamic memory banks / variable-length cross-attention and stay
on PyTorch/MPS.

**Integration point** (verified): `SAM2VideoPredictor.forward_image(img_batch)` is the
*only* caller of the image encoder inside the predictor. It takes a fixed
`(1,3,1024,1024)` float tensor and returns a dict consumed downstream as
`{"backbone_fpn": [3 tensors], "vision_pos_enc": [3 tensors]}`
(`sam2/sam2/sam2_video_predictor.py:1013`, cached per frame in `_get_image_feature`
at `:704`). Swap the encoder here and the rest of SAM 2 is untouched.

Exact encoder outputs (introspected, do not assume):

| output | shape | notes |
| :-- | :-- | :-- |
| `backbone_fpn[0]` (`fpn0`) | `(1, 32, 256, 256)` | after `conv_s0` 1×1 proj |
| `backbone_fpn[1]` (`fpn1`) | `(1, 64, 128, 128)` | after `conv_s1` 1×1 proj |
| `backbone_fpn[2]` (`fpn2`) | `(1, 256, 64, 64)`  | = `vision_features`, **the critical one** |
| `vision_pos_enc[0..2]` | `(1,256,256,256)`,`(1,256,128,128)`,`(1,256,64,64)` | **constant** per resolution |

`vision_pos_enc` comes from `PositionEmbeddingSine`, which is cached by `(H,W)` and
never reads input values → it's a **constant** for the fixed 1024² input. So the
CoreML model only needs to output the **3 value-dependent `backbone_fpn` tensors**;
`vision_pos_enc` is precomputed once in PyTorch and reused every frame.

---

## 4. Hard results (measured on this machine)

Encoder-only, median over 50 frames after warm-up; parity = cosine similarity vs
PyTorch fp32, on real frames.

| variant | fpn0 | fpn1 | **fpn2** | latency | load |
| :-- | :--: | :--: | :--: | --: | --: |
| **PyTorch MPS bf16** (v2 baseline) | ref | ref | ref | **825 ms** (min 462) | fast |
| **CoreML fp16, ComputeUnit.ALL (ANE)** | 0.99999 | 0.99989 | **0.574 ❌** | **195 ms (4.2×)** ✅ | **~9 min ❌** |
| CoreML fp32, CPU_AND_GPU | 1.00000 | 1.00000 | **1.00000 ✅** | 1565 ms (slower) | ~1 s |
| CoreML **mixed** (softmax/norm fp32, rest fp16, ANE) | 0.99999 | 0.99989 | **0.574 ❌** | — | ~7 min |

Reference (why fp16 *should* be fine): PyTorch autocast **fp16** gives fpn2 = 0.99997,
**bf16** = 0.99985. fpn2 values are small & outlier-free (absmax ≈ 2.3).

---

## 5. What's been established (don't re-derive)

- **The traced graph is correct.** CoreML **fp32 is bit-exact** on all 3 outputs. So
  the wrapper, the tracing, and the conversion are right.
- **fpn2 is the only broken output, and only in fp16-on-ANE.** fpn2 is the *only*
  output flowing through the deepest Hiera stage (global-attention blocks) via the FPN
  top-down path; fpn0/fpn1 are shallow lateral 1×1 convs, hence perfect.
- **It is NOT a generic low-precision problem.** PyTorch's own fp16 keeps fpn2 at
  0.99997. The difference: **MPS/GPU fp16 matmul accumulates in fp32; the ANE
  accumulates in fp16.** The deepest attention/FPN sums lose too much in fp16
  accumulation on the ANE.
- **`compute_precision` can't fix it on the ANE.** Marking softmax/layer-norm/reduce
  ops fp32 changed fpn2 by *nothing* (0.574 → 0.574) — the ANE is physically fp16 and
  ignores it. Forcing ops *truly* fp32 pushes them onto the GPU (the fp32 model),
  which is bit-exact but slower than the baseline.
- **The ~9-min load is the ANE compiler**, and it **recurred across processes** (438 s,
  then 558 s — not cached). The fp32/GPU model, by contrast, compiles in ~1 s. So the
  two blockers (accuracy, load-time) are independent.
- **Conversion gotchas already solved** (baked into `scripts/export_coreml.py`):
  - Hiera's `_get_pos_embed` uses `upsample_bicubic2d` (coremltools can't convert it).
    Fixed input ⇒ it's a constant ⇒ precompute it and patch the method to a constant
    lookup (numerically identical).
  - `ct.convert(..., compute_units=ALL)` auto-loads/compiles inline and **aborts the
    process** (`coremldata.bin ... not a valid .mlmodelc`). Fix: `skip_model_load=True`,
    save, load separately.
  - `MLComputePlan.load_from_path` **crashes** (same abort) on this model under
    coremltools 9.0 — so per-op ANE residency couldn't be confirmed via that API.
    (Confirm ANE use another way: Xcode Core ML performance report, or
    `powermetrics`/asitop.)

---

## 6. Open directions (ranked; pick up or replace)

**A. Fix fpn2 accuracy while keeping ANE speed:**
1. **Surgically force only the last Hiera stage to fp32** (so it runs on GPU while
   the earlier stages stay fp16 on ANE). More targeted than the mixed attempt that
   failed. Trades some ANE benefit for correctness — measure the balance.
2. **Downgrade torch to 2.7** (coremltools-tested) and re-convert. The 2.13 conversion
   may be subtly wrong in a way that only bites fp16-on-ANE. Cheap to try; risk: the
   rest of the project pins torch 2.13.
3. **Restructure attention to be fp16-accumulation-safe** before conversion (e.g.
   scale/normalize so partial sums stay in fp16 range; chunked accumulation).
4. **coremltools.optimize** (palettization/quantization-aware) — may change the
   numerics/layout enough to survive, or may not.

**B. Fix the ~9-min load (independent of accuracy):**
5. Compile once to a persistent `.mlmodelc` and load via
   `ct.models.CompiledMLModel(path)` instead of recompiling the `.mlpackage` every
   process. Investigate why the OS ANE cache (`~/Library/Caches/com.apple.e5rt.e5bundlecache`)
   isn't hit across runs.

**C. Confirm the win is real:**
6. Verify ANE residency (Xcode Core ML performance report / powermetrics), then measure
   **end-to-end propagation it/s** (v2 vs v3) and **per-frame mask IoU vs baseline** on
   a real clip — the 4.2× is encoder-only; stages 2–3 still cost.

**D. Beat the whole approach (maybe the ANE isn't the best lever):**
7. v3 already has `PROPAGATION_STRIDE = 2` (SAM2 on keyframes + optical-flow warp
   between) — an orthogonal ~2× that *works today*. Compare/combine.
8. Lower `SAM2_IMAGE_SIZE` (1024 → 768/512) — the encoder cost scales with it and the
   export upscales the matte anyway.
9. A leaner/faster encoder path entirely: MPSGraph, `torch.compile` for MPS, a distilled
   backbone, or converting stages 2–3 too if the memory path can be made static.

---

## 7. Constraints (respect these)

- **Don't break the existing tool.** All new behavior is opt-in behind
  `USE_COREML_ENCODER` (default **False**) with a **PyTorch fallback**. With the flag
  off, v3 must be byte-for-byte v2 (already verified).
- Fixed input shapes only, batch size 1 (ANE dislikes dynamic shapes).
- CoreML outputs must be tensors/tuples, not dicts (hence the wrapper).
- Judge quality by parity (target fpn2 cosine > 0.99) and end-to-end mask IoU, not by
  "it converted".

## 8. Files to look at

- `scripts/export_coreml.py` — the working exporter + eval harness (all gotchas baked
  in). Start here; `--precision {fp16,fp32,mixed}`, `--eval`.
- `scripts/sam2_magic_mask_v3.py` — flag `USE_COREML_ENCODER` + `enable_coreml_encoder()`
  (the `forward_image` swap + fallback). Search those names.
- `RESULTS.md` — the full gate write-up with all numbers.
- `sam2/sam2/sam2_video_predictor.py:1013` (`forward_image`), `:704`
  (`_get_image_feature`); `sam2/sam2/modeling/backbones/hieradet.py:273`
  (`_get_pos_embed`, the bicubic op); `sam2/sam2/configs/sam2/sam2_hiera_t.yaml`.

**Deliverable if you crack it:** an updated `export_coreml.py` (or new approach) that
produces an encoder which is both fast (ideally ANE, < ~300 ms) and accurate (fpn2
cosine > 0.99) and loads in seconds, plus the numbers to prove it.
