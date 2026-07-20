#!/usr/bin/env python
"""End-to-end A/B benchmark: SAM2 video propagation with the PyTorch/MPS encoder
vs the CoreML (fp16, CPU_AND_GPU) encoder.

Replicates the exact inference conditions of sam2_magic_mask_v3.py: MPS device,
process-wide autocast(bfloat16), init_state(offload_video_to_cpu=True), a single
positive point prompt on frame 0 (auto-picked once via YOLOv8-seg and reused by
both modes), forward propagate_in_video over the first N frames.

Usage (from project root):
    ./venv/bin/python scripts/bench_e2e_coreml.py --mode pytorch                # baseline (v2 path, bf16)
    ./venv/bin/python scripts/bench_e2e_coreml.py --mode coreml                 # CoreML encoder, bf16 rest
    ./venv/bin/python scripts/bench_e2e_coreml.py --mode pytorch --half fp16    # fp16 autocast
    ./venv/bin/python scripts/bench_e2e_coreml.py --mode coreml  --half fp16    # fastest measured (1.52x)
    ./venv/bin/python scripts/bench_e2e_coreml.py --compare                     # IoU + speed report

Each mode run writes bench_out/masks_<tag>.npz + timings_<tag>.json
(tag = mode, or "<mode>_fp16" when --half fp16).
"""
import os
import sys
import glob
import json
import time
import argparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))

import numpy as np

OUT_DIR = "bench_out"
N_FRAMES = 120
FRAMES_SRC = None  # auto: first dir under temp_frames/


def frames_dir():
    global FRAMES_SRC
    if FRAMES_SRC is None:
        dirs = sorted(d for d in glob.glob("temp_frames/*") if os.path.isdir(d))
        assert dirs, "no frame dirs under temp_frames/"
        FRAMES_SRC = dirs[0]
    return FRAMES_SRC


def subset_dir(n):
    """Symlink the first n jpgs into a scratch dir so init_state only loads those."""
    src = frames_dir()
    dst = os.path.join(OUT_DIR, f"frames_{n}")
    if os.path.isdir(dst) and len(glob.glob(os.path.join(dst, "*.jpg"))) == n:
        return dst
    os.makedirs(dst, exist_ok=True)
    for f in glob.glob(os.path.join(dst, "*.jpg")):
        os.remove(f)
    for fp in sorted(glob.glob(os.path.join(src, "*.jpg")))[:n]:
        os.symlink(os.path.abspath(fp), os.path.join(dst, os.path.basename(fp)))
    return dst


def pick_prompt():
    """One positive point on frame 0: centroid of YOLOv8m-seg's highest-confidence
    mask. Cached to bench_out/prompt.json so every mode uses the identical prompt."""
    pj = os.path.join(OUT_DIR, "prompt.json")
    if os.path.exists(pj):
        with open(pj) as f:
            return json.load(f)
    import cv2
    from ultralytics import YOLO
    frame0 = sorted(glob.glob(os.path.join(frames_dir(), "*.jpg")))[0]
    img = cv2.imread(frame0)
    h, w = img.shape[:2]
    res = YOLO("models/yolov8m-seg.pt")(img, verbose=False)[0]
    point = [w // 2, h // 2]
    if res.masks is not None and len(res.masks.data) > 0:
        conf = res.boxes.conf.cpu().numpy()
        best = int(conf.argmax())
        m = res.masks.data[best].cpu().numpy()
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
        ys, xs = np.nonzero(m)
        if len(xs) > 0:
            point = [int(xs.mean()), int(ys.mean())]
    prompt = {"frame": 0, "point": point, "conf": float(conf[best]) if res.masks is not None else 0.0}
    with open(pj, "w") as f:
        json.dump(prompt, f)
    print(f"[prompt] frame 0 point={point}")
    return prompt


def run_mode(mode, half="bf16"):
    import torch
    import sam2_magic_mask_v3 as v3
    from sam2.build_sam import build_sam2_video_predictor

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    # replicate v3 main(): process-wide autocast (bf16 = v2/v3 default; fp16 = the
    # measured-faster alternative on this GPU)
    if device.type == "mps":
        dt = torch.bfloat16 if half == "bf16" else torch.float16
        torch.autocast(device_type="mps", dtype=dt).__enter__()

    prompt = pick_prompt()
    fdir = subset_dir(N_FRAMES)

    t0 = time.time()
    predictor = build_sam2_video_predictor(v3.SAM2_CONFIG, v3.SAM2_CHECKPOINT, device=device)
    t_build = time.time() - t0

    enc_times = []
    coreml_active = False
    t0 = time.time()
    if mode == "coreml":
        v3.USE_COREML_ENCODER = True  # module flag gates enable_coreml_encoder
        coreml_active = v3.enable_coreml_encoder(
            predictor, v3.COREML_ENCODER_PATH, device,
            precision=v3.COREML_ENCODER_PRECISION,
        )
        assert coreml_active, "CoreML encoder failed to load -- aborting benchmark"
    t_enc_load = time.time() - t0

    # wrap forward_image to time every encoder call in-context
    inner = predictor.forward_image
    def timed_forward_image(img_batch):
        s = time.time()
        out = inner(img_batch)
        if device.type == "mps":
            torch.mps.synchronize()
        enc_times.append((time.time() - s) * 1000)
        return out
    predictor.forward_image = timed_forward_image

    t0 = time.time()
    state = predictor.init_state(
        video_path=fdir,
        offload_video_to_cpu=v3.OFFLOAD_VIDEO_TO_CPU,
        offload_state_to_cpu=False,
        async_loading_frames=False,
    )
    t_init = time.time() - t0

    predictor.add_new_points_or_box(
        inference_state=state,
        frame_idx=prompt["frame"],
        obj_id=1,
        points=np.array([prompt["point"]], dtype=np.float32),
        labels=np.array([1], dtype=np.int32),
    )

    masks = {}
    frame_times = []
    t_prop0 = time.time()
    t_last = t_prop0
    for f_idx, obj_ids, mask_logits in predictor.propagate_in_video(state, start_frame_idx=0):
        masks[f_idx] = (mask_logits[0] > 0.0).cpu().numpy().squeeze().astype(bool)
        now = time.time()
        frame_times.append((now - t_last) * 1000)
        t_last = now
    t_prop = time.time() - t_prop0

    os.makedirs(OUT_DIR, exist_ok=True)
    tag = mode if half == "bf16" else f"{mode}_{half}"
    idxs = sorted(masks)
    np.savez_compressed(
        os.path.join(OUT_DIR, f"masks_{tag}.npz"),
        idx=np.array(idxs, dtype=np.int32),
        masks=np.stack([masks[i] for i in idxs]).astype(bool),
    )
    ft = sorted(frame_times)
    et = sorted(enc_times)
    timings = {
        "mode": tag, "half": half, "coreml_active": bool(coreml_active),
        "n_frames": len(idxs),
        "t_build_s": round(t_build, 2), "t_enc_load_s": round(t_enc_load, 2),
        "t_init_state_s": round(t_init, 2), "t_propagate_s": round(t_prop, 2),
        "it_per_s": round(len(idxs) / t_prop, 3),
        "frame_ms_median": round(ft[len(ft) // 2], 1) if ft else None,
        "frame_ms_p90": round(ft[int(len(ft) * 0.9)], 1) if ft else None,
        "encoder_calls": len(et),
        "encoder_ms_median": round(et[len(et) // 2], 1) if et else None,
    }
    with open(os.path.join(OUT_DIR, f"timings_{tag}.json"), "w") as f:
        json.dump(timings, f, indent=2)
    print(json.dumps(timings, indent=2))


def compare(baseline="pytorch", others=("coreml", "pytorch_fp16", "coreml_fp16")):
    a = np.load(os.path.join(OUT_DIR, f"masks_{baseline}.npz"))
    ta = json.load(open(os.path.join(OUT_DIR, f"timings_{baseline}.json")))
    ia = {int(i): k for k, i in enumerate(a["idx"])}
    print("\n================ E2E report (baseline: %s bf16) ================" % baseline)
    print(f"baseline: {ta['it_per_s']} it/s, frame median {ta['frame_ms_median']} ms, "
          f"encoder median {ta['encoder_ms_median']} ms")
    for name in others:
        mp = os.path.join(OUT_DIR, f"masks_{name}.npz")
        tp = os.path.join(OUT_DIR, f"timings_{name}.json")
        if not (os.path.exists(mp) and os.path.exists(tp)):
            continue
        b = np.load(mp)
        tb = json.load(open(tp))
        ib = {int(i): k for k, i in enumerate(b["idx"])}
        common = sorted(set(ia) & set(ib))
        ious, empties = [], 0
        for i in common:
            ma, mb = a["masks"][ia[i]], b["masks"][ib[i]]
            u = np.logical_or(ma, mb).sum()
            if u == 0:
                empties += 1
                continue
            ious.append(np.logical_and(ma, mb).sum() / u)
        ious = np.array(ious)
        print(f"\n--- {name} vs {baseline}")
        print(f"  frames: {len(common)} (both-empty: {empties})")
        print(f"  mask IoU: mean={ious.mean():.4f} min={ious.min():.4f} "
              f"p5={np.percentile(ious, 5):.4f}  <0.99: {(ious < 0.99).sum()}  <0.90: {(ious < 0.90).sum()}")
        print(f"  speed: {tb['it_per_s']} it/s ({tb['it_per_s'] / ta['it_per_s']:.2f}x), "
              f"frame median {tb['frame_ms_median']} ms, encoder median {tb['encoder_ms_median']} ms")


def main():
    global N_FRAMES
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pytorch", "coreml"])
    ap.add_argument("--half", choices=["bf16", "fp16"], default="bf16")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--frames", type=int, default=N_FRAMES)
    args = ap.parse_args()
    N_FRAMES = args.frames
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.mode:
        run_mode(args.mode, half=args.half)
    if args.compare:
        compare()


if __name__ == "__main__":
    main()
