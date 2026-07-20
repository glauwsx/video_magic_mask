# CoreML / ANE encoder — Milestone 0 & 1 results

> 📁 **Historical dev record.** Script names `sam2_magic_mask_v2/v3.py` below
> refer to what now lives in `archive/`; the current production GUI is
> `scripts/sam2_magic_mask.py` (v5), which inherits the CoreML encoder
> configuration measured here unchanged.

> ✅ **RESOLVED 2026-07-19 — read "Milestone 1.5 — Resolution" at the bottom.**
> The fp16 CoreML encoder executed on **CPU_AND_GPU** is exact (fpn2 cosine
> 0.99998), loads in ~2 s, and ships **default-on** in v3. The "hard tradeoff"
> below was an artifact of an untested cell in the precision×compute-unit matrix,
> and several numbers in this file (notably the 825 ms MPS baseline and the
> "fp16-accumulation" diagnosis) did not survive re-measurement. Sections above
> the Resolution are kept as the historical record.

Goal: move SAM 2's per-frame **image encoder** (the dominant tracking cost) off the
PyTorch/MPS GPU and onto the Apple Neural Engine (ANE) via CoreML, keeping the rest
of SAM 2 (prompt encoder, mask decoder, memory attention) on PyTorch/MPS.

Environment: macOS 26.5.2 (Apple Silicon), Python 3.12.6, torch 2.13.0,
coremltools 9.0, SAM 2 tiny (`sam2_hiera_t`), input `(1,3,1024,1024)`.

> ⚠️ **torch 2.13.0 is newer than coremltools 9.0's tested range (max 2.7.0).**
> This turned out to matter — see the fp16 parity issue below.

---

## Milestone 0 — YOLOv8-seg → CoreML  ✅

`YOLO("models/yolov8m-seg.pt").export(format="coreml", nms=True, half=True)`

- Exported cleanly to `models/yolov8m-seg.mlpackage` (52 MB) in ~20 s.
- 806 ops converted with no unsupported-op failures.
- Loads and runs. (Detection is not the bottleneck for tracking, so this is just
  the low-risk warm-up that proves the CoreML/ANE toolchain works end to end.)

---

## Milestone 1 — SAM 2 image encoder → CoreML

### What was built
- `nn.Module` wrapper around `image_encoder` **+ the `conv_s0`/`conv_s1` high-res
  projections** that `forward_image()` applies. It returns a **tuple of the 3
  value-dependent `backbone_fpn` tensors** (CoreML can't output dicts):

  | output | shape | source |
  | :-- | :-- | :-- |
  | `fpn0` | `(1, 32, 256, 256)` | `conv_s0(backbone_fpn[0])` |
  | `fpn1` | `(1, 64, 128, 128)` | `conv_s1(backbone_fpn[1])` |
  | `fpn2` | `(1, 256, 64, 64)`  | `backbone_fpn[2]` = `vision_features` |

- **`vision_pos_enc` is deliberately NOT exported.** It comes from
  `PositionEmbeddingSine`, which is cached by `(H,W)` and never reads the input
  values — i.e. it is **constant** for the fixed 1024² input. v3 precomputes it once
  in PyTorch and reuses it every frame (saves ~44 MB of constant tensors in the
  model and the per-frame copy off the accelerator). `vision_features` is also not
  needed downstream (`_get_image_feature` only forwards `backbone_fpn` +
  `vision_pos_enc`).

### Conversion issue that had to be fixed
- Hiera's `_get_pos_embed` bicubic-interpolates a 7×7 learned embedding to the patch
  grid → `upsample_bicubic2d`, which **coremltools cannot convert**. Because the
  input size is fixed, this interpolation is a **constant**, so the exporter
  precomputes it and replaces the op with a constant lookup (numerically identical).
  After that, `torch.jit.trace` + `ct.convert` succeed.
- `ct.convert(..., compute_units=ALL)` **auto-loads/compiles the model inline**, and
  that compile is what aborts the process (`coremldata.bin ... not a valid .mlmodelc`).
  Fix: `skip_model_load=True`, save, then load in a separate step.

### Numerical parity (real frames from `temp_frames/`, cosine vs PyTorch fp32)

| output | **CoreML fp16 / ANE** | CoreML fp32 / GPU | PyTorch fp16 (autocast, ref) |
| :-- | :--: | :--: | :--: |
| fpn0 | 0.99999 ✅ | 1.00000 ✅ | 1.00000 |
| fpn1 | 0.99989 ✅ | 1.00000 ✅ | 0.99999 |
| **fpn2** | **0.574 ❌** | **1.00000 ✅** | **0.99997** |

**fpn2 (= `vision_features`, the primary feature for the mask decoder + memory
attention) is destroyed by the default fp16 conversion.** A cosine of 0.57 means
masks would be wrong. Diagnosis:

- The fpn2 values are small and well-behaved (absmax ≈ 2.3, no outliers), so this is
  **not** an inherent low-precision problem.
- **PyTorch's own fp16 and bf16 reproduce fpn2 nearly perfectly** (0.99997 / 0.99985).
- **CoreML fp32 is bit-exact** (1.00000) — so the traced graph is correct.
- Therefore the failure is **fp16 numerical instability in CoreML's execution**, not
  a graph bug. fpn2 is the *only* output that flows through the deepest Hiera stage
  (the global-attention blocks) via the FPN top-down path; fpn0/fpn1 are pure lateral
  1×1 convs, which is why only fpn2 breaks. PyTorch autocast keeps `softmax`/
  `layer_norm` in fp32 (hence its fp16 is fine); CoreML's blanket fp16 does not.
  **→ Fixable** by keeping those ops in fp32 (mixed precision). [Result: see below.]

### Latency (median over 50 frames after warm-up, encoder only)

| variant | median | min | vs MPS | parity |
| :-- | --: | --: | :--: | :--: |
| **PyTorch MPS bf16** (v2 baseline) | 824.8 ms | 462.4 ms | 1.0× | ref |
| **CoreML fp16, ComputeUnit.ALL (ANE)** | **194.8 ms** | 138.5 ms | **4.23× faster** ✅ | fpn2 ❌ |
| CoreML fp32, CPU_AND_GPU | 1564.8 ms | 591.5 ms | 0.53× (slower) | ✅ |

- The fp16/ANE path is **~4× faster** than the current MPS encoder — the win the
  plan was looking for.
- The fp32/GPU path has **perfect parity** but is **slower than the status quo**, so
  it is not a shortcut around the fp16 problem.

### Compute-unit residency
- `MLComputePlan.load_from_path` **crashes** on this model under coremltools 9.0
  (same `coremldata.bin` C++ abort), so I could not get a per-op device breakdown.
- Indirect evidence the ANE was used for the fp16 model: (a) the 4.2× speedup over
  the GPU, and (b) the enormous first-load compile time (below) is characteristic of
  the ANE compiler, not the GPU/CPU compiler (fp32/GPU compiles in ~1 s).
- **Not yet definitively confirmed on the ANE** — pending an Xcode Core ML
  performance report or `powermetrics`/asitop showing ANE activity.

### ⚠️ Load / compile time — a second, independent blocker
- First `MLModel(fp16, ComputeUnit.ALL)` load: **438–558 s (~7–9 min)**, and it
  **recurred on the next process** (not cached across runs). This is the ANE
  compilation. The fp32/GPU model, by contrast, loads in **~1 s**.
- A ~9-minute compile on every launch is unusable interactively unless the compiled
  artifact is cached/persisted (save the `.mlmodelc` and load via `CompiledMLModel`,
  or otherwise reuse the OS ANE cache). This needs to be solved before the fp16/ANE
  path is shippable, independently of the parity fix.

---

## Mixed-precision fix (softmax/layer_norm in fp32, rest fp16 on ANE)

Mirrors PyTorch autocast's fp16 policy to fix fpn2 while keeping the heavy conv/matmul
ops in fp16 on the ANE.

Result (`ct.transform.FP16ComputePrecision` keeping `softmax`, `layer_norm`,
`reduce_*`, `rsqrt`, `sqrt`, norms in fp32; rest fp16; `ComputeUnit.ALL`):

| output | mixed (fp32 norms) on ANE | pure fp16 on ANE |
| :-- | :--: | :--: |
| fpn0 | 0.99999 | 0.99999 |
| fpn1 | 0.99989 | 0.99989 |
| **fpn2** | **0.5736 ❌** | **0.5736 ❌** |

**The fix did NOT work — fpn2 is byte-for-byte as broken as pure fp16, and the load
still took 442 s.** This rules out the softmax/layer-norm hypothesis and points to
the real cause: **the ANE executes matmuls with fp16 accumulation**, whereas MPS/GPU
fp16 accumulates in fp32. That is why PyTorch fp16 keeps fpn2 at 0.99997 but ANE fp16
collapses it to 0.57 — the deepest Hiera stage's attention/FPN sums lose too much in
fp16 accumulation, and `compute_precision` can't fix it because the ANE ignores it
(the ANE is physically fp16). Keeping those ops truly fp32 forces them off the ANE
(the fp32/GPU model), which is bit-exact but slower than the MPS baseline.

**Net: there is a hard tension — ANE speed *requires* fp16, but this model's deepest
feature is fp16-accumulation-fragile on the ANE.** Untried directions that might break
it: force just the *last Hiera stage* to fp32 (surgical, run only that stage on GPU,
earlier stages fp16 on ANE); downgrade torch to 2.7 (coremltools-tested) in case the
2.13 conversion is subtly wrong; restructure attention to be fp16-accumulation-safe;
or abandon the ANE and pursue a different speedup (leaner encoder, `image_size` 512,
the existing `PROPAGATION_STRIDE` frame-skip, MPSGraph).

---

## GATE decision

**Raw speed: PASS (4.23×). Correctness & UX: FAIL as-is → do NOT enable by default.**

The plan's gate ("is CoreML-on-ANE clearly faster than the MPS fp16 encoder?") is
met — but shipping it also requires the encoder to be *correct* and *loadable*, and
right now it is neither with the default fp16 export:

1. **fpn2 parity fails** (cosine 0.57) → masks would be wrong. Harder than first
   thought: the obvious fp32-softmax/LN fix did **not** help (see above); it's ANE
   fp16-accumulation, so the fix likely needs the whole deepest stage off-ANE or a
   different tack.
2. **~9-min uncached ANE compile per launch** → not interactive. Needs a compiled-
   model caching strategy.
3. **ANE residency unconfirmed** (MLComputePlan crashes) — verify with Xcode/powermetrics.

### Recommendation
- **Milestone 2 (integrate default-on): NOT YET.** Ship v3 with
  `USE_COREML_ENCODER = False` (opt-in), fully wired with a PyTorch fallback, so the
  path can be exercised and finished without disturbing the working tool.
- **Conditional GO to finish M1**, in this order:
  1. Fix fpn2 accuracy on the ANE (the easy mixed-precision fix failed — try forcing
     only the last Hiera stage to fp32, a torch 2.7 downgrade, or a
     fp16-accumulation-safe attention). Target fpn2 cosine > 0.99.
  2. Solve the ANE compile-caching so load is a one-time cost, then re-benchmark
     end-to-end propagation it/s (v2 vs v3) and per-frame mask IoU vs baseline.
  3. Confirm ANE residency (Xcode Core ML performance report).
  - If 1–3 hold, flip the default and proceed. The 4× encoder speedup makes this
    worthwhile, but only after correctness + load-time are fixed.
- **Milestone 3 (decoder/memory to CoreML): defer.** Only worth it after M1/M2 land.
- **This is a genuinely hard tradeoff worth a fresh set of eyes** — see
  `docs/coreml_ane_handoff.md` for a self-contained brief.

### How to reproduce
```bash
./venv/bin/python scripts/export_coreml.py --eval          # export both + parity/bench
# then, to try it in the GUI, set USE_COREML_ENCODER = True in
# scripts/sam2_magic_mask_v3.py (see the flag comment for precision options)
./venv/bin/python scripts/sam2_magic_mask_v3.py
```

---

# Milestone 1.5 — Resolution (2026-07-19, Fable)

## TL;DR

The blocking "tradeoff" dissolved once the full precision × compute-unit matrix
was measured. The previous rounds only ever tested (fp16, ANE) and (fp32, GPU);
the winning cell (fp16, **GPU**) had never been run:

| fp16 encoder on | fpn2 cosine | latency (median, cool) | load |
| :-- | :--: | --: | --: |
| ComputeUnit.ALL → ANE (original export) | 0.574 ❌ | 131–173 ms | 240–558 s, **never cached** ❌ |
| ComputeUnit.ALL → ANE (chunked-SDPA export, now default) | 0.9999 ✅ | 143 ms | ~4 min, never cached ❌ |
| **CPU_AND_GPU → GPU** | **0.99998 ✅** | **~222–228 ms** | **0.4–2 s ✅** |
| CPU_ONLY | NaN ❌ | 570 ms | ~1 s |

Shipped config: `USE_COREML_ENCODER = True` + `COREML_COMPUTE_UNITS = "cpu_gpu"`
(v3 default; flag off ⇒ byte-for-byte v2, load failure ⇒ silent PyTorch fallback).

## Corrections to the earlier diagnosis (with evidence)

1. **"The ANE accumulates in fp16 and the deepest features can't survive it" — wrong.**
   - A hook sweep over every intermediate tensor (scripts run on real frames)
     found *no* fp16 range hazard anywhere: residual-stream absmax ≤ 5.1,
     worst LayerNorm sum-of-squares ≈ 117 (fp16 max: 65504).
   - A worst-case fp16 *emulation* of the whole encoder in PyTorch — naive
     fp16 LayerNorm decomposition, raw fp16 running sums, decomposed fp16
     softmax-attention — still yields fpn2 cosine **1.0000**. No arithmetic
     path to 0.574 exists. The ANE result is a **compiler/runtime bug**, not a
     precision limitation. (Prime structural suspect: the fused
     `scaled_dot_product_attention` at 4096 tokens in Hiera's 3 global-attention
     blocks — the only construct unique to the broken fpn2 path; see the
     root-cause experiment below.)
2. **"Keeping softmax/LN in fp32 changed nothing, so precision hints don't work" —
   the hint *did* apply.** A MIL op census of the mixed package shows all 24
   `layer_norm` ops genuinely FLOAT32 (with casts). It changed nothing because
   LayerNorm was never the problem (see 1).
3. **The 825 ms MPS-bf16 baseline was polluted.** Re-measured on an idle machine:
   **278 ms** median (min 275, tight spread; the old measurement's 462–825
   spread indicates contention during that session). Consequently the honest
   encoder-only story is 278 → 222 ms (**1.25×**), not 4.2×.
4. **bfloat16 was the wrong autocast dtype all along.** MPS encoder medians:
   bf16 278 ms, **fp16 213 ms**, fp32 251 ms — bf16 is the *slowest* of the
   three on this GPU (emulated). PyTorch fp16 parity was already known-good
   (fpn2 0.99997).

## Load time: the ANE compile is genuinely uncacheable (and now irrelevant)

Clean protocol (same untouched .mlpackage, two fresh processes, no re-export in
between): load#1 250.7 s, load#2 239.8 s; `~/Library/Caches/com.apple.e5rt.e5bundlecache`
size identical before/after both loads — the OS never persists this model's ANE
specialization. Blocker confirmed real, root cause OS-side, and moot on the GPU
path (0.4–2 s loads).

## Two process-abort gotchas fixed in `export_coreml.py`

Both abort the *whole process* from C++ (uncatchable in Python), and both were
masking results behind buffered pipes:

1. **`MLComputePlan.load_from_path` aborts on this model** (known from the first
   round). It ran *after* parity+benchmark inside `--eval`; through a pipe, the
   abort discarded all buffered eval output, which made healthy runs look like
   conversion crashes for an entire afternoon. It now runs in a throwaway
   subprocess; eval output is safe.
2. **Loading a package from the process that just converted/saved it** (or while
   that process is still alive) can abort with
   `coremldata.bin ... is not a valid .mlmodelc`. `--eval` now re-executes
   itself in a fresh process after export, the exporter drops its model
   references after `save`, and saves go to a temp package that is atomically
   swapped in (which also protects the previous good package).

## End-to-end gate (120-frame propagation, real footage, same YOLO-picked prompt)

| config | it/s | vs v2 default | frame median | encoder median | mask IoU vs baseline (mean / min) |
| :-- | :--: | :--: | --: | --: | :--: |
| A. PyTorch bf16 (v2 default) | 0.794 | 1.00× | 1289 ms | 280 ms | — |
| B. CoreML enc + bf16 | 0.801 | 1.01× | 1234 ms | 230 ms | 0.9995 / 0.9977 |
| C. PyTorch fp16 | 0.904 | 1.14× | 1136 ms | 280 ms | 0.9994 / 0.9948 |
| **D. CoreML enc + fp16** | **1.208** | **1.52×** | **824 ms** | 221 ms | 0.9994 / 0.9949 |

No frame in any config dropped below IoU 0.99 vs baseline. The B→D jump is
super-additive: with the encoder out of the PyTorch/MPS stream, the fp16
decoder/memory stages also run substantially faster (no autocast cast-ops or
allocator pressure from 1024² encoder activations in the MPS queue).

Config D was re-run cool with the final shipped package (chunked-SDPA export):
**1.199 it/s (1.51×), frame median 851 ms (p90 857), encoder 229 ms, IoU
mean 0.9994 / min 0.9949, zero frames <0.99** — reproducing the original D
measurement within 1%.

**Gate decision:** parity ✅ (0.99998 ≫ 0.99), load ✅ (~2 s), E2E ✅ (≥1.0×,
masks unchanged) → `USE_COREML_ENCODER` flipped to **True**. `HALF_DTYPE` was
initially left at `bfloat16` for byte-for-byte v2 parity, then flipped to
**`torch.float16`** at the owner's speed-with-quality request — v3 now ships the
full **1.51–1.52×** config D by default; `sam2_magic_mask_v2.py` remains the
untouched bf16 reference (reproduce:
`./venv/bin/python scripts/bench_e2e_coreml.py --mode pytorch|coreml
[--half fp16]` then `--compare`).

## Where the next real speedup lives

At 1024², the encoder is only ~22% of the per-frame cost (280 of 1289 ms).
~1000 ms/frame goes to the SAM head + memory attention + memory encoder on
PyTorch/MPS. That stack — not the encoder — is now the dominant lever
(candidates: fp16 by default, fewer/smaller memory frames, fusing/compiling the
memory attention, or CoreML-izing stages 2–3 if their memory bank can be made
static-shaped).

## ANE root cause: the fused SDPA kernel at 4096 tokens (found and worked around)

Two mathematically exact rewrites of *only* the 3 global-attention blocks were
exported to fp16 and run on `ComputeUnit.ALL`:

| global attention exported as | fpn2 on ANE | ANE latency | ANE load |
| :-- | :--: | --: | --: |
| 1 fused SDPA, 4096 queries (original) | 0.574 ❌ | 131–173 ms | ~4 min, uncached |
| **4 fused SDPA chunks, 1024 queries each** | **0.9999 ✅** | **143 ms** | ~4 min, uncached |
| decomposed matmul→softmax→matmul | 0.9999 ✅ | 159 ms | ~4.6 min, uncached |

Splitting the queries of a softmax-attention is a no-op mathematically (softmax
is per-query-row), and it flips fpn2 from 0.574 to 0.9999 — the corruption is
**inside the ANE's fused-SDPA execution at seq_len 4096**, full stop. The
exporter now emits the chunked form by default (`--no-chunked-sdpa` restores the
old graph): the GPU pays ~1% (225 → 228 ms, cool-machine ABA test) and the same
.mlpackage becomes correct on every compute-unit set. The ANE also becomes the
fastest correct backend (143 ms) — still unshippable interactively only because
of the ~4-min uncacheable per-load compile.

## Benchmarking hygiene on this machine (why numbers disagreed across sessions)

Sustained load thermally throttles this machine *fast*: in one ABA run the same
GPU benchmark went 225 ms → 582 ms within ~3 minutes of continuous inference,
and an eval sandwiched between two 4-min ANE compiles measured the MPS encoder
at 350 ms vs 278 ms cool. This (plus whatever else ran during the original
Milestone-1 session) is the most plausible origin of the historical "825 ms MPS
baseline" — treat any number measured while compiles/benchmarks were running as
inflated, and quote cool-machine medians.
