#!/usr/bin/env python
"""Regenerate the CoreML models used by the CoreML-accelerated masking path.

Milestone 0 : YOLOv8-seg  -> models/yolov8m-seg.mlpackage      (via Ultralytics)
Milestone 1 : SAM2 image encoder -> models/sam2_image_encoder.mlpackage

The SAM2 encoder is wrapped so it takes a fixed (1,3,1024,1024) float tensor and
returns a TUPLE of the three value-dependent backbone_fpn tensors (post conv_s0/s1
high-res projection). The positional encoding (vision_pos_enc) is intentionally NOT
exported: it depends only on the (fixed) input resolution, so it is a constant that
sam2_magic_mask.py precomputes once in PyTorch and reuses every frame.

Run from the project ROOT:
    ./venv/bin/python scripts/export_coreml.py            # export both models
    ./venv/bin/python scripts/export_coreml.py --eval     # export + parity + benchmark
    ./venv/bin/python scripts/export_coreml.py --only sam2 --eval
    ./venv/bin/python scripts/export_coreml.py --only yolo

PRODUCTION CONFIG (measured, see RESULTS.md "Milestone 1.5"): precision=fp16
executed on CPU_AND_GPU -- numerically exact (fpn2 cosine 0.99998 vs PyTorch
fp32), ~222 ms/frame, loads in ~0.5-2 s.

ANE STATUS: the fused scaled_dot_product_attention at 4096 tokens (Hiera's 3
global-attention blocks) is MIS-EXECUTED by the ANE (fpn2 cosine 0.574; an ANE
compiler/kernel bug -- worst-case fp16-arithmetic emulation cannot reproduce it,
and no precision hint fixes it). The default export therefore chunks those
queries into exact 1024-row slices (_ChunkedGlobalSDPA), after which the SAME
package is also correct on the ANE (fpn2 cosine 0.9999, ~143 ms). The ANE still
compiles for ~4 min on EVERY load (the OS e5 cache never retains this model), so
ComputeUnit.ALL remains a non-default for interactive use; CPU_ONLY fp16 is
broken (NaNs). Use CPU_AND_GPU.
"""
import os
import sys
import time
import glob
import argparse
import statistics
import shutil

# Always operate from the project root so relative model/frame paths resolve.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)

import numpy as np

SAM2_CONFIG = "sam2_hiera_t.yaml"
SAM2_CHECKPOINT = "models/sam2_t.pt"
YOLO_CHECKPOINT = "models/yolov8m-seg.pt"
ENCODER_MLPKG = "models/sam2_image_encoder.mlpackage"
IMG_SIZE = 1024
IMG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMG_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# --------------------------------------------------------------------------- M0
def export_yolo():
    from ultralytics import YOLO
    print(f"\n[M0] Exporting {YOLO_CHECKPOINT} -> CoreML (nms=True, half=True)...")
    t0 = time.time()
    out = YOLO(YOLO_CHECKPOINT).export(format="coreml", nms=True, half=True, imgsz=640)
    print(f"[M0] done in {time.time()-t0:.1f}s -> {out}")
    return out


# --------------------------------------------------------------------------- M1
def build_encoder_wrapper():
    """Build the SAM2 predictor on CPU and return (EncoderWrapper, example_input)."""
    import torch
    import torch.nn as nn
    from sam2.build_sam import build_sam2_video_predictor

    class EncoderWrapper(nn.Module):
        """SAM2 image encoder + the high-res conv_s0/s1 projections that
        forward_image() applies. Returns the 3 backbone_fpn tensors as a tuple."""
        def __init__(self, model):
            super().__init__()
            self.image_encoder = model.image_encoder
            self.use_high_res = model.use_high_res_features_in_sam
            self.conv_s0 = model.sam_mask_decoder.conv_s0
            self.conv_s1 = model.sam_mask_decoder.conv_s1

        def forward(self, x):
            out = self.image_encoder(x)
            f0, f1, f2 = out["backbone_fpn"][0], out["backbone_fpn"][1], out["backbone_fpn"][2]
            if self.use_high_res:
                f0 = self.conv_s0(f0)
                f1 = self.conv_s1(f1)
            return f0, f1, f2

    model = build_sam2_video_predictor(
        SAM2_CONFIG, SAM2_CHECKPOINT, device=torch.device("cpu")
    ).eval()
    example = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)

    # Hiera's _get_pos_embed bicubic-interpolates a 7x7 learned embedding up to the
    # patch grid. For a fixed input size this is a constant, and coremltools has no
    # upsample_bicubic2d op. Precompute it and replace the method with a constant
    # lookup (numerically identical to the original path).
    trunk = model.image_encoder.trunk
    with torch.inference_mode():
        hw = tuple(trunk.patch_embed(example).shape[1:3])
        const_pos = trunk._get_pos_embed(hw).detach().clone()
    trunk.register_buffer("_const_pos_embed", const_pos, persistent=False)
    trunk._get_pos_embed = lambda hw_arg, _t=trunk: _t._const_pos_embed
    print(f"[M1] Patched bicubic pos_embed -> constant {tuple(const_pos.shape)} (hw={hw})")

    return EncoderWrapper(model).eval(), example


# Ops kept in fp32 under the "mixed" precision policy. Mirrors PyTorch autocast's
# fp16 policy: the numerically sensitive normalization/softmax ops that otherwise
# corrupt the deepest feature map (fpn2) when run in fp16 on CoreML.
_MIXED_KEEP_FP32 = {"softmax", "layer_norm", "l2_norm", "batch_norm", "instance_norm",
                    "reduce_mean", "reduce_sum", "reduce_max", "rsqrt", "sqrt"}


class _ChunkedGlobalSDPA:
    """Trace-time patch: split scaled_dot_product_attention queries into 1024-row
    chunks whenever seq_len >= 2048 (i.e. only Hiera's 3 global-attention blocks,
    4096 tokens at 1024^2 input). Mathematically exact -- softmax is per-query-row,
    so chunking Q changes nothing in fp32 and parity stays 1.0.

    Why: the ANE mis-executes the single fused SDPA op at seq_len 4096 (fpn2
    cosine 0.574; an ANE compiler/kernel bug -- no fp16-arithmetic emulation can
    reproduce it). With chunked queries the SAME model is correct everywhere:
    GPU (production) AND ANE (fpn2 cosine 0.9999, ~143 ms), so an accidental
    ComputeUnit.ALL load can no longer silently corrupt masks. The ANE's ~4-min
    uncacheable compile still makes it a non-default for interactive use.
    """
    CHUNK = 1024
    THRESHOLD = 2048

    def __enter__(self):
        import torch
        import torch.nn.functional as F
        self._orig = F.scaled_dot_product_attention

        def chunked(q, k, v, *a, **kw):
            L = q.shape[-2]
            if L >= self.THRESHOLD:
                outs = [self._orig(q[..., i:i + self.CHUNK, :], k, v, *a, **kw)
                        for i in range(0, L, self.CHUNK)]
                return torch.cat(outs, dim=-2)
            return self._orig(q, k, v, *a, **kw)

        F.scaled_dot_product_attention = chunked
        return self

    def __exit__(self, *exc):
        import torch.nn.functional as F
        F.scaled_dot_product_attention = self._orig
        return False


def export_encoder(precision="fp16", chunk_sdpa=True):
    """precision: 'fp16' (production -- exact AND fast when executed on
    CPU_AND_GPU), 'fp32' (bit-exact everywhere but ~2x slower than fp16-on-GPU),
    or 'mixed' (LN in fp32; historical experiment -- it proved the ANE corruption
    is not a LayerNorm-precision issue). chunk_sdpa: export global attention as
    chunked SDPA (exact; makes the model correct on the ANE too -- see
    _ChunkedGlobalSDPA)."""
    import torch
    import contextlib
    import coremltools as ct

    print(f"\n[M1] Building SAM2 predictor (CPU) and wrapping image encoder...")
    wrapper, example = build_encoder_wrapper()

    with torch.inference_mode():
        ref = wrapper(example)
    print("[M1] wrapper outputs:", [tuple(t.shape) for t in ref])

    print(f"[M1] Tracing (torch.jit.trace, chunked global SDPA: {chunk_sdpa})...")
    sdpa_ctx = _ChunkedGlobalSDPA() if chunk_sdpa else contextlib.nullcontext()
    with torch.inference_mode(), sdpa_ctx:
        traced = torch.jit.trace(wrapper, example, check_trace=False)

    if precision == "fp32":
        compute_precision = ct.precision.FLOAT32
    elif precision == "mixed":
        compute_precision = ct.transform.FP16ComputePrecision(
            op_selector=lambda op: op.op_type not in _MIXED_KEEP_FP32
        )
    else:
        compute_precision = ct.precision.FLOAT16

    # Move any existing target package aside BEFORE converting. If a package at
    # this path was ever loaded with ComputeUnit.ALL, an OS-level cache entry keeps
    # referencing the path and conversion can abort the whole process with
    # "coremldata.bin ... is not a valid .mlmodelc" while it exists (reproduced
    # 2/3 runs). Renaming it away avoids the abort and doubles as a rollback copy.
    stale_pkg = ENCODER_MLPKG.replace(".mlpackage", ".stale.mlpackage")
    if os.path.exists(ENCODER_MLPKG):
        if os.path.exists(stale_pkg):
            shutil.rmtree(stale_pkg)
        os.rename(ENCODER_MLPKG, stale_pkg)

    # compute_units here only affects inline loading (skipped below); the saved
    # .mlpackage is unit-agnostic and every loader picks its units explicitly.
    # Use CPU_AND_GPU so conversion NEVER initializes the ANE/E5 stack: with
    # ComputeUnit.ALL, a stale OS cache entry from an earlier ANE load of the
    # target path can abort the whole process during convert with
    # "coremldata.bin ... is not a valid .mlmodelc" (reproduced repeatedly).
    print(f"[M1] Converting to CoreML (precision={precision}, macOS15)...")
    t0 = time.time()
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="image", shape=(1, 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)],
        outputs=[ct.TensorType(name="fpn0"), ct.TensorType(name="fpn1"), ct.TensorType(name="fpn2")],
        compute_precision=compute_precision,
        compute_units=ct.ComputeUnit.CPU_AND_GPU,
        minimum_deployment_target=ct.target.macOS15,
        # Do NOT load/compile inline: a failure there would abort the whole
        # process before the model is saved.
        skip_model_load=True,
    )
    print(f"[M1] convert done in {time.time()-t0:.1f}s")
    # Save to a temp path first, then swap. This never leaves the target half-written
    # and keeps the previous good package if conversion/saving dies mid-way.
    tmp_pkg = ENCODER_MLPKG.replace(".mlpackage", ".new.mlpackage")
    if os.path.exists(tmp_pkg):
        shutil.rmtree(tmp_pkg)
    mlmodel.save(tmp_pkg)
    # Drop every reference to the converted model BEFORE anyone loads the package:
    # while the mlmodel object is alive, the saved package can still be incomplete
    # (lazy blob finalization) and loading it -- even from another process while
    # this one is alive -- aborts with "coremldata.bin ... not a valid .mlmodelc".
    del mlmodel
    import gc
    gc.collect()
    if os.path.exists(ENCODER_MLPKG):
        shutil.rmtree(ENCODER_MLPKG)
    os.rename(tmp_pkg, ENCODER_MLPKG)
    if os.path.exists(stale_pkg):
        shutil.rmtree(stale_pkg)
    print(f"[M1] saved -> {ENCODER_MLPKG}")
    return ENCODER_MLPKG


# ------------------------------------------------------------------------- eval
def _load_frame(path):
    import cv2
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    img = (img - IMG_MEAN) / IMG_STD
    return np.ascontiguousarray(np.transpose(img, (2, 0, 1))[None], dtype=np.float32)


def _cosine(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def resolve_compute_units(compute_units, precision):
    """Map the CLI choice to a ct.ComputeUnit. 'auto' = CPU_AND_GPU for every
    precision: seconds to load and exact. ALL (ANE) is exact only with the default
    chunked-SDPA export and pays a ~4-min uncached compile per load; CPU produces
    NaNs in fp16 -- see module docstring."""
    import coremltools as ct
    table = {
        "cpu_gpu": ct.ComputeUnit.CPU_AND_GPU,
        "all": ct.ComputeUnit.ALL,
        "cpu": ct.ComputeUnit.CPU_ONLY,
    }
    if compute_units == "auto":
        return ct.ComputeUnit.CPU_AND_GPU
    return table[compute_units]


def eval_encoder(n_bench=50, precision="fp16", compute_units="auto"):
    import torch
    import coremltools as ct

    frames = sorted(glob.glob("temp_frames/*/*.jpg"))[:8]
    if not frames:
        print("[eval] no frames in temp_frames/ — skipping parity/benchmark")
        return

    unit = resolve_compute_units(compute_units, precision)
    print(f"\n[eval] Loading {ENCODER_MLPKG} (compute_units={unit.name}).")
    if unit == ct.ComputeUnit.ALL:
        print("[eval] NOTE: ComputeUnit.ALL engages the ANE: ~4-min uncached compile "
              "on every load; output is correct only with the default chunked-SDPA "
              "export (a --no-chunked-sdpa package corrupts fpn2 on the ANE).")
    t0 = time.time()
    cm = ct.models.MLModel(ENCODER_MLPKG, compute_units=unit)
    print(f"[eval] load/compile took {time.time()-t0:.1f}s")

    wrapper, _ = build_encoder_wrapper()  # CPU fp32 reference

    print(f"\n[eval] === Parity on {len(frames)} frames (CoreML {precision} vs PyTorch fp32) ===")
    names = ["fpn0", "fpn1", "fpn2"]
    agg = {n: {"cos": [], "mad": []} for n in names}
    for fp in frames:
        x = _load_frame(fp)
        with torch.inference_mode():
            pt = wrapper(torch.from_numpy(x))
        out = cm.predict({"image": x})
        by_shape = {tuple(v.shape): v for v in out.values()}
        for i, n in enumerate(names):
            pi = pt[i].numpy(); ci = by_shape[tuple(pi.shape)]
            agg[n]["cos"].append(_cosine(pi, ci))
            agg[n]["mad"].append(float(np.max(np.abs(pi - ci))))
    for n in names:
        c, m = agg[n]["cos"], agg[n]["mad"]
        print(f"  {n}: cosine min={min(c):.5f} mean={sum(c)/len(c):.5f} | "
              f"max_abs_diff max={max(m):.4f} mean={sum(m)/len(m):.4f}")

    x0 = _load_frame(frames[0])
    print(f"\n[eval] === Benchmark ({n_bench} frames, median after warmup) ===")
    mps_med = None
    if torch.backends.mps.is_available():
        mps_wrap, _ = build_encoder_wrapper()
        mps_wrap = mps_wrap.to("mps")
        xt = torch.from_numpy(x0).to("mps")
        with torch.inference_mode(), torch.autocast("mps", dtype=torch.bfloat16):
            for _ in range(5):
                _ = mps_wrap(xt); torch.mps.synchronize()
            ts = []
            for _ in range(n_bench):
                t0 = time.time(); _ = mps_wrap(xt); torch.mps.synchronize()
                ts.append((time.time()-t0)*1000)
        mps_med = statistics.median(ts)
        print(f"  PyTorch MPS bf16: median {mps_med:6.1f} ms  (min {min(ts):.1f})")

    for _ in range(5):
        _ = cm.predict({"image": x0})
    ts = []
    for _ in range(n_bench):
        t0 = time.time(); _ = cm.predict({"image": x0}); ts.append((time.time()-t0)*1000)
    cm_med = statistics.median(ts)
    print(f"  CoreML ({unit.name}): median {cm_med:6.1f} ms  (min {min(ts):.1f})")
    if mps_med:
        print(f"  --> speedup CoreML vs MPS: {mps_med/cm_med:.2f}x")

    print("\n[eval] === Compute-unit residency (MLComputePlan) ===")
    # MLComputePlan.load_from_path aborts the whole process on this model (C++
    # ios_base::failure, not a catchable Python exception) -- the same abort that
    # masked eval results behind buffered pipes for a whole afternoon. Run it in a
    # THROWAWAY subprocess so the crash cannot take the eval down with it.
    probe = (
        "import coremltools as ct\n"
        "from coremltools.models.compute_plan import MLComputePlan\n"
        f"plan = MLComputePlan.load_from_path({ENCODER_MLPKG!r}, compute_units=ct.ComputeUnit.{unit.name})\n"
        "counts = {}\n"
        "for func in plan.model_structure.program.functions.values():\n"
        "    for op in func.block.operations:\n"
        "        du = plan.get_compute_device_usage_for_mlprogram_operation(op)\n"
        "        if du is None: continue\n"
        "        dev = type(du.preferred_compute_device).__name__\n"
        "        counts[dev] = counts.get(dev, 0) + 1\n"
        "total = sum(counts.values()) or 1\n"
        "for dev, c in sorted(counts.items(), key=lambda kv: -kv[1]):\n"
        "    print(f'  {dev}: {c} ops ({100*c/total:.1f}%)')\n"
    )
    import subprocess
    r = subprocess.run([sys.executable, "-u", "-c", probe], capture_output=True,
                       text=True, timeout=600)
    out = (r.stdout or "").strip()
    if r.returncode == 0 and out:
        print(out)
    else:
        print(f"  MLComputePlan unavailable (subprocess rc={r.returncode}; known to "
              f"abort on this model/OS). Residency must be inferred from latency + "
              f"powermetrics instead.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["yolo", "sam2"], help="export just one model")
    ap.add_argument("--precision", choices=["fp16", "fp32", "mixed"], default="fp16",
                    help="sam2 encoder precision: fp16 (production; exact on GPU), "
                         "fp32 (bit-exact but ~2x slower), mixed (LN fp32, historical)")
    ap.add_argument("--compute-units", choices=["auto", "cpu_gpu", "all", "cpu"],
                    default="auto",
                    help="execution units for --eval: auto=cpu_gpu (seconds to load, "
                         "exact); all reaches the ANE (exact only with the default "
                         "chunked-SDPA export; ~4-min uncached compile per load); "
                         "cpu is broken in fp16 (NaNs)")
    ap.add_argument("--no-chunked-sdpa", action="store_true",
                    help="export the global-attention blocks as single fused SDPA "
                         "ops instead of exact 1024-query chunks (reintroduces the "
                         "ANE fpn2 corruption; GPU output is identical either way)")
    ap.add_argument("--eval", action="store_true",
                    help="after export, run parity + benchmark + compute-unit report")
    ap.add_argument("--skip-export", action="store_true",
                    help="with --eval: evaluate the existing .mlpackage without "
                         "re-exporting (also used internally, see below)")
    ap.add_argument("--bench-frames", type=int, default=50)
    args = ap.parse_args()

    if args.only != "sam2":
        export_yolo()
    if args.only != "yolo":
        if not args.skip_export:
            export_encoder(precision=args.precision,
                           chunk_sdpa=not args.no_chunked_sdpa)
        if args.eval:
            if args.skip_export:
                eval_encoder(n_bench=args.bench_frames, precision=args.precision,
                             compute_units=args.compute_units)
            else:
                # Run the eval in a FRESH process. After ct.convert has run in a
                # process, a subsequent MLModel() load in that same process can
                # abort with a C++ "coremldata.bin ... is not a valid .mlmodelc"
                # exception (reproduced consistently with torch 2.13 +
                # coremltools 9.0; a fresh process loads the same package fine).
                import subprocess
                cmd = [sys.executable, "-u", os.path.abspath(__file__), "--only", "sam2",
                       "--skip-export", "--eval",
                       "--precision", args.precision,
                       "--compute-units", args.compute_units,
                       "--bench-frames", str(args.bench_frames)]
                print(f"\n[eval] re-exec in fresh process: {' '.join(cmd)}")
                sys.stdout.flush()
                subprocess.run(cmd, check=False)
    elif args.eval:
        print("--eval only applies to the sam2 encoder; nothing to evaluate for yolo.")

    print("\nDone.")


if __name__ == "__main__":
    main()
