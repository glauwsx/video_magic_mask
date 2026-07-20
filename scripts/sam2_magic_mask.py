"""Magic Mask Studio V5 -- SAM2 tracking + ViTMatte "Matte Finesse".

Selection / tracking (inherited from v4, unchanged workflow):

- AUTO: shows the YOLOv8 detection boxes; left-click adds the instance mask
  under the click to the frame's mask, right-click removes it.
- BRUSH: paints/erases anything YOLO misses.
- Z cycles a cursor-following loupe (1x off / 2x / 3x / 5x) in EVERY mode --
  including the matte preview, for close inspection of exported edge quality.
- SAM never sees clicks -- at SPACE the composed mask is fed to SAM2 as a mask
  prompt and SAM2 propagates it over the IN..OUT range (incremental re-track,
  lost-target auto-jump, S-key stride, CoreML fp16 encoder all inherited).

V5 -- the "Magic Mask" gap-closer. Research on DaVinci Resolve's Magic Mask
(docs/davinci_magic_mask_research.md) shows it is prompted segmentation +
tracking + CLASSICAL matte post-processing ("Matte Finesse"), not learned
matting -- hair/semi-transparency is its documented weakness. V5 therefore:

1. Clones the proven Matte Finesse control surface: EDGE WIDTH, IN/OUT RATIO
   (choke/spread), CLEAN BLACK / CLEAN WHITE, BLUR, CONSISTENCY (temporal
   stabilizer) -- all live sliders in the new side panel.
2. Goes one step further than Resolve with a real learned matting head:
   the tracked SAM2 mask is eroded/dilated into an automatic trimap and
   ViTMatte (hustvl/vitmatte-small-composition-1k, lazy-loaded, runs on MPS)
   predicts true per-pixel alpha inside the uncertainty band, then a GPU
   guided filter upscales it against the full-resolution frame. Soft fabric
   edges, motion blur and stray hair land in the matte instead of a hard
   cutout. Without transformers/weights the exporter transparently falls
   back to the v4 guided-filter matte (all sliders except EDGE WIDTH /
   CONSISTENCY still apply).
3. M-key / side-panel PREVIEW composites the current frame's matte live
   (green-screen comp or raw alpha view) so the sliders can be tuned before
   committing to a full export.

The UI was rebuilt in a HUD / FUI style (1280x720 canvas: 960x540 viewport,
right tool rail, bottom timeline deck) with hitbox-registry mouse handling.

Run from the project root:  ./venv/bin/python scripts/sam2_magic_mask.py
"""
import os
import sys
import ssl
import time
import gc
import urllib.request
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import subprocess
import shutil
import tqdm
import collections

# Global settings
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SAM2_CHECKPOINT = "models/sam2_t.pt"
SAM2_CONFIG = "sam2_hiera_t.yaml"  # registered name in sam2
YOLO_CHECKPOINT = "models/yolov8m-seg.pt"  # yolov8m-seg (Medium)

# --- Performance tuning ---
# Half precision is the single biggest speedup: SAM2's Hiera image encoder runs at
# 1024x1024 per frame and otherwise defaults to float32 on MPS. This wraps YOLO
# too; if masks/detections come out wrong or empty, set to False.
#
# DTYPE CHOICE (measured 2026-07, see RESULTS.md "2x2 completion" + E2E matrix):
# bfloat16 is the SLOWEST of the three dtypes on this Apple GPU (encoder median
# 278 ms vs fp16 213 ms vs fp32 251 ms -- bf16 is emulated). torch.float16
# measured 1.14x end-to-end alone, and 1.51-1.52x combined with
# USE_COREML_ENCODER (the current default), with per-frame mask IoU >= 0.9948 vs
# bf16 (never <0.99 over 120 frames). float16 is the default per the owner's
# speed-with-quality request; set back to torch.bfloat16 to reproduce v2's exact
# numerics (v2 itself is untouched and remains the bf16 reference).
USE_HALF_PRECISION = True
HALF_DTYPE = torch.float16
# Keep the decoded video frames on the CPU and copy each to the GPU only when
# needed. This is REQUIRED for anything but very short clips: SAM2 loads frames at
# SAM2_IMAGE_SIZE**2 float32, so e.g. 1440 frames at 1024 on-device = ~18 GB and
# blows past the Metal buffer limit. The per-frame copy is ~1 ms, negligible next
# to ~0.5 s of inference, so there is no real speed cost to leaving this on.
OFFLOAD_VIDEO_TO_CPU = True
# SAM2's internal working resolution. The Hiera image encoder runs at this size on
# EVERY frame and is the dominant cost, so this is the main speed<->quality dial
# (NOT the input video resolution -- SAM2 rescales every frame to this anyway).
# The model is trained at 1024; lowering to 768 (~1.5x faster) or 512 (~2-3x
# faster) gives coarser mask EDGES, but the export upscales + guided-filters the
# mask against the original video, so a lower value is usually fine for a matte.
SAM2_IMAGE_SIZE = 1024
# Frame-skip tracking: SAM2 runs only on every Nth frame (keyframes) and the frames
# in between are filled by warping the mask with Gunnar Farneback optical flow. This
# is the main speedup when SAM2's per-frame cost is overhead-bound (so lowering
# SAM2_IMAGE_SIZE didn't help). Roughly ~N x faster on the SAM2 part; higher stride
# = faster but more drift on fast motion. 1 = pure SAM2 every frame (original path).
# This is only the STARTUP DEFAULT: press the S key in the GUI to cycle the stride
# through 1/2/3/4 at runtime (shown next to the frame counter).
PROPAGATION_STRIDE = 2

# --- Incremental re-track + lost-target detection ---
# After the first TRACK, pressing SPACE again re-tracks ONLY from
# (earliest new/changed keyframe - REFINE_BACKTRACK) to the OUT point; frames
# before that keep their existing masks. The backtrack margin exists because the
# user rarely lands exactly on the first bad frame -- starting a few frames
# early lets the new keyframe's conditioning blend over the uncertain zone.
REFINE_BACKTRACK = 5
# During propagation every produced mask is watched for two "target lost"
# signals: its area collapsing below LOST_AREA_RATIO of the rolling median of
# recent frames, and SAM2's own object_score_logits going negative ("object not
# present"). LOST_MIN_BASELINE px (at 960x540) mutes both checks for tiny
# targets, LOST_WARMUP healthy frames are needed before checks start, and a
# loss is only flagged after LOST_PATIENCE consecutive suspicious frames (so a
# 1-frame flicker/occlusion never fires). On a flag, the GUI jumps to the first
# suspicious frame so the fix + incremental re-track loop starts right there.
LOST_AREA_RATIO = 0.25
LOST_MIN_BASELINE = 400
LOST_WARMUP = 5
LOST_PATIENCE = 2

# --- CoreML image encoder (fp16 on the GPU via Core ML) ---
# SAM2's Hiera image encoder is the dominant per-frame cost and normally runs on
# the GPU via PyTorch/MPS. When this flag is on, that encoder runs instead as a
# CoreML model (models/sam2_image_encoder.mlpackage). Everything downstream (prompt
# encoder, mask decoder, memory attention) stays on PyTorch/MPS. If the model is
# missing or fails to load/validate, we transparently fall back to the PyTorch
# encoder -- so with this flag OFF the tool is byte-for-byte identical to v2.
#
# Generate the model with:  ./venv/bin/python scripts/export_coreml.py --eval
#
# Measured (RESULTS.md, 2026-07): the fp16 CoreML encoder on COMPUTE UNITS =
# CPU_AND_GPU matches PyTorch fp32 (fpn2 cosine 0.99998), loads in ~2 s, and cuts
# the encoder from 280 ms to ~222 ms. End-to-end (120-frame propagation, mask IoU
# vs baseline always >= 0.9949): 1.01x with the default bf16 autocast, and 1.52x
# when HALF_DTYPE = torch.float16 (see the dtype note above) -- moving the encoder
# off PyTorch also speeds up the rest of the fp16 pipeline. DEFAULT ON per the
# RESULTS.md gate: parity + load-time + E2E all pass; with the flag OFF v3 remains
# byte-for-byte v2, and any load failure still falls back to PyTorch silently.
#
# The old "hard tradeoff" (fast-but-broken ANE vs exact-but-slow fp32) was an
# artifact of only ever testing fp16 on the ANE: the ANE *mis-executed* the fused
# 4096-token global-attention SDPA (fpn2 cosine 0.57 -- an ANE kernel bug, not a
# precision limit), and CPU fp16 yields NaNs. The exporter now emits that
# attention in exact 1024-query chunks, so the current .mlpackage is correct on
# the ANE too (fpn2 0.9999, ~143 ms) -- but the ANE recompiles for ~4 min on
# EVERY load (the OS never caches it), so "all" stays impractical for the GUI.
USE_COREML_ENCODER = True
COREML_ENCODER_PATH = "models/sam2_image_encoder.mlpackage"
COREML_ENCODER_PRECISION = "fp16"  # "fp16" (production) or "fp32" (bit-exact, ~2x slower)
COREML_COMPUTE_UNITS = "cpu_gpu"   # "cpu_gpu" (fast, seconds to load) | "all" (ANE: ~4-min load)

# --- V5: ViTMatte "Matte Finesse" (learned alpha matting on the export path) ---
# The tracked SAM2 mask is a BINARY cutout. When matting is enabled, each
# exported frame runs: SAM2 mask -> auto trimap (erode/dilate by the EDGE WIDTH
# slider) -> ViTMatte predicts real per-pixel alpha inside the unknown band ->
# GPU guided filter upscales that alpha against the full-res frame. ViTMatte
# runs at MATTE_MAX_SIDE long-side resolution (~0.7 s/frame at 1024 on an
# Apple-Silicon GPU); raise it for finer hair at a linear cost. The model
# (~100 MB) lazy-downloads from the Hugging Face Hub on first use and is cached
# under ~/.cache/huggingface. If transformers or the weights are unavailable
# the exporter falls back to the v4 guided-filter matte automatically.
MATTE_MODEL_ID = "hustvl/vitmatte-small-composition-1k"
MATTE_MAX_SIDE = 1024
# Default slider values (all runtime-adjustable in the MATTE FINESSE panel;
# names follow DaVinci Resolve's Matte Finesse controls where they match).
MATTE_DEFAULTS = {
    "matte_band": 8,       # EDGE WIDTH: trimap unknown half-band, px at matte res
    "matte_shift": 0,      # IN/OUT RATIO: choke(-)/spread(+) the mask, px
    "matte_black": 0.04,   # CLEAN BLACK: alpha below this clips to 0
    "matte_white": 0.96,   # CLEAN WHITE: alpha above this clips to 1
    "matte_soften": 2,     # BLUR: gaussian radius on the final matte, px
    "matte_consist": 0.30, # CONSISTENCY: flow-warped EMA weight (0 = off)
}
# --- Export format & contents (both cyclable live via the OUTPUT buttons) ---
# EXPORT_FORMAT picks the matte container:
#   "mp4"        : 8-bit grayscale mp4v matte -- universal but lossy (legacy).
#   "prores4444" : ONE compositing-ready .mov -- RGB = untouched source frame,
#                  alpha = the matte (ProRes 4444, 10-bit yuva444p10le).
#                  Needs the `ffmpeg` binary on PATH (called as an external
#                  process, so MIT licensing is unaffected). If ffmpeg is
#                  missing the export falls back to "mp4" with a notice.
#   "png_seq"    : lossless 16-bit grayscale PNGs in masked/<clip>_matte/,
#                  named %05d.png so file names == source frame numbers.
EXPORT_FORMAT = "mp4"
# EXPORT_OUTPUTS picks what gets written each export:
#   "both" = matte + green-screen comp preview / "matte" / "green" = one only.
# The comp preview is always an 8-bit mp4 regardless of EXPORT_FORMAT.
EXPORT_OUTPUTS = "both"

# --- V5 HUD / FUI theme -------------------------------------------------------
# Style: "HUD / Sci-Fi FUI" -- thin 1px structural lines, deep blue-black
# panels, a single cyan accent with magenta reserved for user data (keyframes /
# masks) and amber for the IN/OUT range. All colors are BGR (OpenCV order).
UI_W, UI_H = 1280, 720          # canvas: 960x540 viewport + right rail + deck
VIDEO_W, VIDEO_H = 960, 540
C_BG        = (18, 13, 8)       # window background
C_PANEL     = (30, 22, 13)      # side rail / deck base
C_PANEL2    = (46, 34, 20)      # raised element (buttons, tracks)
C_LINE      = (66, 50, 30)      # hairline separators
C_LINE_HI   = (150, 118, 10)    # brighter structural line
C_ACCENT    = (255, 229, 0)     # HUD cyan  (RGB 0,229,255)
C_ACCENT_DIM= (150, 118, 10)    # dimmed cyan
C_MAGENTA   = (210, 46, 255)    # user keyframes / composed masks
C_AMBER     = (32, 176, 255)    # IN/OUT + notices
C_GREEN     = (118, 213, 43)    # success / export
C_RED       = (87, 71, 255)     # danger / erase
C_TEXT      = (220, 214, 200)
C_TEXT_DIM  = (133, 120, 94)
C_TEXT_FAINT= (84, 74, 58)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def hud_text(img, s, org, scale=0.38, color=C_TEXT, thick=1):
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def hud_brackets(img, x1, y1, x2, y2, arm=14, color=C_ACCENT_DIM, thick=1):
    """Corner brackets -- the FUI viewport frame."""
    for cx, cy, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1),
                           (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (cx, cy), (cx + dx * arm, cy), color, thick, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * arm), color, thick, cv2.LINE_AA)


# Import SAM 2 and YOLO
try:
    from sam2.build_sam import build_sam2_video_predictor
    from ultralytics import YOLO
except ImportError:
    print("Error: Could not import SAM 2 or Ultralytics YOLO. Make sure your virtual environment is active.")
    sys.exit(1)


def enable_coreml_encoder(predictor, mlpackage_path, device, precision="fp16",
                          progress_cb=None):
    """Swap SAM2's PyTorch image encoder for a CoreML model (fp16 on the GPU).

    forward_image() is the only caller of image_encoder inside the video predictor,
    and its result is consumed as a {"backbone_fpn", "vision_pos_enc"} dict. We keep
    the constant vision_pos_enc (it depends only on the fixed 1024x1024 resolution)
    from one PyTorch forward and reuse it every frame, and let the CoreML model
    produce the three value-dependent backbone_fpn tensors on each frame.

    Returns True on success; on ANY failure it leaves the predictor untouched
    (PyTorch fallback) and returns False.
    """
    def log(msg):
        print(f"[CoreML] {msg}")
        if progress_cb:
            progress_cb(msg)

    if not USE_COREML_ENCODER:
        return False
    try:
        import coremltools as ct
    except ImportError:
        log("coremltools not installed; using PyTorch encoder.")
        return False
    if not os.path.exists(mlpackage_path):
        log(f"{mlpackage_path} not found (run scripts/export_coreml.py); using PyTorch.")
        return False

    try:
        # CPU_AND_GPU loads in seconds and is exact. ALL engages the ANE: with the
        # current chunked-SDPA export it is exact too (and ~1.5x faster), but the
        # ANE recompiles for ~4 min on EVERY load (never OS-cached), so it is not
        # the default. CPU_ONLY produces NaNs in fp16. See RESULTS.md.
        unit = (ct.ComputeUnit.ALL if COREML_COMPUTE_UNITS == "all"
                else ct.ComputeUnit.CPU_AND_GPU)
        log(f"Loading CoreML encoder ({precision}, {unit.name})...")
        if unit == ct.ComputeUnit.ALL:
            log("NOTE: ComputeUnit.ALL triggers a ~4-minute uncached ANE compile "
                "on every launch.")
        cm = ct.models.MLModel(mlpackage_path, compute_units=unit)

        # Precompute the constant positional encoding + capture the expected fpn
        # shapes/dtypes by running the ORIGINAL PyTorch forward_image once.
        pytorch_forward_image = predictor.forward_image
        img_size = predictor.image_size
        dummy = torch.zeros(1, 3, img_size, img_size, device=device, dtype=torch.float32)
        with torch.inference_mode():
            ref = pytorch_forward_image(dummy)
        pos_enc = [p.detach().clone() for p in ref["vision_pos_enc"]]
        fpn_shapes = [tuple(t.shape) for t in ref["backbone_fpn"]]
        fpn_dtype = ref["backbone_fpn"][0].dtype

        # Warm up + validate the CoreML outputs cover every expected fpn shape.
        cm_out = cm.predict({"image": dummy.detach().to("cpu", torch.float32).numpy()})
        by_shape = {tuple(v.shape): v for v in cm_out.values()}
        for s in fpn_shapes:
            if s not in by_shape:
                raise RuntimeError(f"CoreML model has no output of shape {s}")

        def coreml_forward_image(img_batch):
            x = img_batch.detach().to("cpu", dtype=torch.float32).contiguous().numpy()
            out = cm.predict({"image": x})
            bs = {tuple(v.shape): v for v in out.values()}
            fpn = [torch.from_numpy(np.ascontiguousarray(bs[s])).to(device=device, dtype=fpn_dtype)
                   for s in fpn_shapes]
            return {
                "backbone_fpn": fpn,
                "vision_pos_enc": list(pos_enc),
                "vision_features": fpn[-1],
            }

        predictor.forward_image = coreml_forward_image
        predictor._coreml_encoder = cm  # keep a reference alive
        log(f"CoreML encoder active (precision={precision}, {unit.name}).")
        return True
    except Exception as e:
        import traceback
        traceback.print_exc()
        log(f"encoder load failed ({e}); falling back to PyTorch/MPS.")
        return False

# Dynamic tqdm patcher to redirect SAM 2 inner progress bars into OpenCV window
class TqdmRedirector:
    def __init__(self, gui, msg_prefix="Loading"):
        self.gui = gui
        self.msg_prefix = msg_prefix
        self.devnull = None
        
    def __enter__(self):
        self.devnull = open(os.devnull, "w")
        self.original_init = tqdm.tqdm.__init__
        self.original_update = tqdm.tqdm.update
        self.original_close = tqdm.tqdm.close
        
        gui_self = self.gui
        prefix = self.msg_prefix
        null_file = self.devnull
        
        def new_init(tqdm_self, *args, **kwargs):
            # Redirect terminal print target to devnull
            kwargs["file"] = null_file
            self.original_init(tqdm_self, *args, **kwargs)
            tqdm_self.gui_msg = kwargs.get("desc", prefix)
            
        def new_update(tqdm_self, n=1):
            res = self.original_update(tqdm_self, n)
            if tqdm_self.total and tqdm_self.total > 0:
                pct = tqdm_self.n / tqdm_self.total
                gui_self.progress_pct = pct
                gui_self.progress_msg = f"{tqdm_self.gui_msg}: {tqdm_self.n}/{tqdm_self.total}"
                gui_self.draw_and_show_progress()
            return res
            
        def new_close(tqdm_self):
            res = self.original_close(tqdm_self)
            gui_self.progress_pct = 0.0
            gui_self.progress_msg = ""
            return res
            
        tqdm.tqdm.__init__ = new_init
        tqdm.tqdm.update = new_update
        tqdm.tqdm.close = new_close
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        tqdm.tqdm.__init__ = self.original_init
        tqdm.tqdm.update = self.original_update
        tqdm.tqdm.close = self.original_close
        if self.devnull:
            self.devnull.close()

# Guided Filter implementation on PyTorch MPS GPU
def guided_filter_pytorch(guide, src, radius, eps):
    pad = radius
    kernel_size = 2 * radius + 1
    
    def box_filter(x):
        x_pad = F.pad(x, (pad, pad, pad, pad), mode='replicate')
        return F.avg_pool2d(x_pad, kernel_size=kernel_size, stride=1)
        
    mean_I = box_filter(guide)
    mean_p = box_filter(src)
    mean_Ip = box_filter(guide * src)
    cov_Ip = mean_Ip - mean_I * mean_p
    
    mean_II = box_filter(guide * guide)
    var_I = mean_II - mean_I * mean_I
    
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    
    mean_a = box_filter(a)
    mean_b = box_filter(b)
    
    q = mean_a * guide + mean_b
    return q


def download_file(url, dst):
    """Download with normal TLS verification; on cert failure (common on macOS
    Pythons without 'Install Certificates.command') retry unverified with a loud
    warning instead of disabling SSL process-wide."""
    try:
        urllib.request.urlretrieve(url, dst)
    except ssl.SSLError:
        print(f"WARNING: TLS certificate verification failed for {url}.\n"
              f"         Retrying WITHOUT verification for this download only.\n"
              f"         To fix permanently run: /Applications/Python*/Install Certificates.command")
        ctx = ssl._create_unverified_context()
        with urllib.request.urlopen(url, context=ctx) as r, open(dst, "wb") as f:
            shutil.copyfileobj(r, f)


def shift_mask(mask_u8, px):
    """Choke (px<0) or spread (px>0) a uint8 0/255 mask -- the IN/OUT RATIO
    control. No-op at px=0."""
    if px == 0:
        return mask_u8
    r = abs(int(px))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask_u8, k) if px > 0 else cv2.erode(mask_u8, k)


def finesse_alpha(alpha, black, white, soften):
    """The classical Matte Finesse tail shared by both matte engines:
    CLEAN BLACK / CLEAN WHITE level clips, then BLUR. alpha float32 0..1."""
    if white <= black:
        white = black + 1e-3
    alpha = np.clip((alpha - black) / (white - black), 0.0, 1.0)
    if soften > 0:
        ksz = 2 * int(soften) + 1
        alpha = cv2.GaussianBlur(alpha, (ksz, ksz), 0)
    return alpha


class MatteEngine:
    """Lazy ViTMatte wrapper: binary mask -> auto trimap -> per-pixel alpha.

    Runs at a capped resolution (max_side) and returns alpha at the INPUT frame
    resolution; the caller decides how to upscale further (the exporter uses the
    full-res guided filter). Holds the CONSISTENCY temporal state: a flow-warped
    EMA of the previous frame's alpha at matte resolution -- call
    reset_temporal() at every export start / range break.

    States: not loaded (first use triggers load), loaded, or failed (self.error
    holds the reason and every alpha() call returns None so callers fall back)."""

    def __init__(self, model_id=MATTE_MODEL_ID, device=None):
        self.model_id = model_id
        self.device = device if device is not None else DEVICE
        self.processor = None
        self.model = None
        self.error = None
        self._prev_alpha = None
        self._prev_gray = None

    @property
    def loaded(self):
        return self.model is not None

    def ensure_loaded(self, progress_cb=None):
        """Import transformers + fetch weights on first call. True on success."""
        if self.loaded:
            return True
        if self.error is not None:
            return False

        def log(msg):
            print(f"[Matte] {msg}")
            if progress_cb:
                progress_cb(msg)

        try:
            log("Importing transformers...")
            from transformers import VitMatteImageProcessor, VitMatteForImageMatting
            log(f"Loading {self.model_id} (downloads ~100 MB on first use)...")
            self.processor = VitMatteImageProcessor.from_pretrained(self.model_id)
            model = VitMatteForImageMatting.from_pretrained(self.model_id)
            self.model = model.to(self.device).eval()
            log("ViTMatte ready.")
            return True
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.processor = None
            self.model = None
            log(f"ViTMatte unavailable ({self.error}); using guided-filter matte.")
            return False

    def reset_temporal(self):
        self._prev_alpha = None
        self._prev_gray = None

    def make_trimap(self, mask_u8, band):
        """0/128/255 trimap from a 0/255 mask: erode->definite FG, dilate bound
        -> definite BG, the ring between is the unknown band ViTMatte solves."""
        band = max(1, int(band))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
        fg = cv2.erode(mask_u8, k)
        allowed = cv2.dilate(mask_u8, k)
        trimap = np.full(mask_u8.shape, 128, np.uint8)
        trimap[allowed == 0] = 0
        trimap[fg == 255] = 255
        return trimap

    def alpha(self, frame_bgr, mask_bool, band=8, shift=0,
              consistency=0.0, max_side=MATTE_MAX_SIDE):
        """float32 alpha (0..1) at frame_bgr resolution, or None on failure
        (engine unavailable / degenerate trimap) -- callers then fall back."""
        if not self.ensure_loaded():
            return None
        H, W = frame_bgr.shape[:2]
        scale = min(1.0, max_side / float(max(H, W)))
        Wm, Hm = max(64, int(round(W * scale))), max(64, int(round(H * scale)))

        rgb_m = cv2.cvtColor(cv2.resize(frame_bgr, (Wm, Hm), interpolation=cv2.INTER_AREA)
                             if (Wm, Hm) != (W, H) else frame_bgr, cv2.COLOR_BGR2RGB)
        mask_m = cv2.resize(mask_bool.astype(np.uint8) * 255, (Wm, Hm),
                            interpolation=cv2.INTER_NEAREST)
        mask_m = shift_mask(mask_m, shift)
        trimap = self.make_trimap(mask_m, band)
        # Degenerate trimaps (all-BG after a big choke, or no unknown band on a
        # tiny blob) aren't worth a ViTMatte call.
        if not (trimap == 255).any() and not (trimap == 128).any():
            return np.zeros((H, W), np.float32)

        try:
            inputs = self.processor(images=rgb_m, trimaps=trimap, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.inference_mode():
                out = self.model(**inputs)
            a = out.alphas[0, 0].float().cpu().numpy()[:Hm, :Wm]  # undo /32 pad
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            print(f"[Matte] inference failed ({self.error}); falling back.")
            return None
        # The trimap's definite regions are ground truth; ViTMatte only ever
        # decides the unknown band.
        a = np.where(trimap == 255, 1.0, np.where(trimap == 0, 0.0, a)).astype(np.float32)

        # CONSISTENCY: blend with the previous alpha warped by optical flow --
        # the anti-flicker DaVinci exposes under the same name.
        gray_m = cv2.cvtColor(rgb_m, cv2.COLOR_RGB2GRAY)
        w = float(np.clip(consistency, 0.0, 0.9))
        if w > 0 and self._prev_alpha is not None and self._prev_alpha.shape == a.shape:
            flow = cv2.calcOpticalFlowFarneback(self._prev_gray, gray_m, None,
                                                0.5, 3, 15, 3, 5, 1.2, 0)
            mx, my = np.meshgrid(np.arange(Wm), np.arange(Hm))
            warped = cv2.remap(self._prev_alpha, (mx + flow[..., 0]).astype(np.float32),
                               (my + flow[..., 1]).astype(np.float32), cv2.INTER_LINEAR)
            a = (1.0 - w) * a + w * warped
            # Never let the EMA fight the trimap's certain regions.
            a = np.where(trimap == 255, 1.0, np.where(trimap == 0, 0.0, a)).astype(np.float32)
        self._prev_alpha = a.copy()
        self._prev_gray = gray_m

        if (Wm, Hm) != (W, H):
            a = cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)
        return a


class TrackLossDetector:
    """Rolling-baseline monitor fed once per frame during SAM2 propagation.

    Remembers the FIRST frame where the target was probably lost, using two
    signals: the mask area collapsing below LOST_AREA_RATIO of the median area
    of recent healthy frames, and SAM2's object_score_logits going negative.
    Prompt (keyframe) frames are user ground truth: they refresh the baseline
    and never count as lost. Suspicious frames are NOT added to the baseline,
    so a real loss can't drag the baseline down and mask itself."""

    def __init__(self):
        self.areas = collections.deque(maxlen=15)
        self.streak = 0
        self.candidate = None
        self.first_lost = None
        self.reason = ""

    def update(self, frame_idx, area, score, is_prompt=False):
        if self.first_lost is not None:
            return
        if is_prompt:
            self.areas.append(area)
            self.streak = 0
            self.candidate = None
            return
        baseline = float(np.median(self.areas)) if len(self.areas) >= LOST_WARMUP else 0.0
        suspicious = False
        if baseline >= LOST_MIN_BASELINE:
            if area < LOST_AREA_RATIO * baseline:
                suspicious = True
                why = f"mask area {int(area)}px collapsed vs recent ~{int(baseline)}px"
            elif score is not None and score < 0:
                suspicious = True
                why = f"SAM2 object score went negative ({score:.2f})"
        if suspicious:
            if self.streak == 0:
                self.candidate = frame_idx
                self.reason = why
            self.streak += 1
            if self.streak >= LOST_PATIENCE:
                self.first_lost = self.candidate
        else:
            self.streak = 0
            self.candidate = None
            self.areas.append(area)

class MagicMaskGUI:
    def __init__(self):
        # Initialization state variables
        self.model_loaded = False
        self.video_loaded = False
        self.video_path = None
        self.video_name = None
        
        # Threading/Event triggers
        self.trigger_import_dialog = False
        
        # State variables
        # Active tool: None (neutral scrubbing -- video clicks do nothing),
        # "auto" (YOLO boxes shown, click-select), or "brush". Toggled by the
        # AUTO / BRUSH toolbar buttons or the Tab key.
        self.tool_mode = None
        self.brush_type = "add"   # "add" or "erase"
        self.brush_radius = 15
        # Runtime-adjustable keyframe stride (S key cycles 1..4). 1 = SAM2 on every
        # frame (best quality, slowest); N>1 = SAM2 on every Nth frame + optical
        # flow in between (~N x faster on the SAM2 part, slight drift on fast motion).
        self.propagation_stride = PROPAGATION_STRIDE
        self.current_frame = 0
        self.start_frame = 0
        self.end_frame = 0
        
        # Play/Pause variables
        self.is_playing = False

        # True while a long GPU op (propagation / baseline / export) is running.
        # draw_and_show_progress() pumps cv2.waitKey(1) each frame, which can
        # otherwise dispatch the mouse callback re-entrantly and mutate SAM2 state
        # mid-propagation. This flag makes handle_mouse ignore input during that time.
        self.is_tracking = False
        
        # Visual progress bar variables
        self.progress_pct = 0.0
        self.progress_msg = ""
        
        # Mouse tracking
        self.mouse_pos = (0, 0)
        self.mouse_pressed = False
        self.last_brush_pos = None
        self.mouse_over_video = False
        # (x, y, label, timestamp) of the last click-select, for a fading ring
        self.last_patch_click = None
        # Brush-mode loupe zoom factor; Z cycles 1 (off) -> 2 -> 3 -> 5 -> 1
        self.loupe_zoom = 1
        # Transient on-screen notice (e.g. "prompt outside IN/OUT range")
        self.flash_msg = ""
        self.flash_until = 0.0
        
        # Model variables
        self.predictor = None
        self.yolo_model = None
        self.inference_state = None
        self.width = 0
        self.height = 0
        self.fps = 24.0
        self.total_frames = 0
        self.temp_frames_dir = None
        
        # Separate mask caches
        self.sam_mask_cache = None
        self.refined_frames = set()
        
        # Brush masks
        self.brush_masks_dict = {}
        self.yolo_masks_cache = {}

        # Incremental re-track bookkeeping: which keyframes changed since the
        # last TRACK, whether a TRACK has completed for the current IN/OUT
        # range, and whether something (keyframe deleted, tracking error)
        # forces the next TRACK to run the full range again.
        self.dirty_prompt_frames = set()
        self.tracked_once = False
        self.force_full_track = False
        self.last_track_range = None

        # --- V5 Matte Finesse state ---
        self.matte_engine = MatteEngine()
        self.matte_enabled = True          # OFF -> classic guided-filter matte
        # 0 = off, 1 = green-screen comp, 2 = raw alpha (M key cycles)
        self.matte_preview_mode = 0
        self._matte_prev_cache = {}        # (frame, params) -> alpha540 float32
        self._preview_busy = False         # re-entrancy guard for _get_preview_alpha
        self._timeline_drag = False
        for attr, val in MATTE_DEFAULTS.items():
            setattr(self, attr, val)

        # Export options (cycled by the OUTPUT-section buttons; constants above
        # are just the startup values, sanitized here so a typo can't crash).
        self.export_format = (EXPORT_FORMAT if EXPORT_FORMAT in
                              ("mp4", "prores4444", "png_seq") else "mp4")
        self.export_outputs = (EXPORT_OUTPUTS if EXPORT_OUTPUTS in
                               ("both", "matte", "green") else "both")

        # UI hitbox registry, rebuilt on every render: id -> (x1, y1, x2, y2).
        self.hit = {}
        self.active_slider = None          # slider id being dragged
        # Slider defs: (id/attr, label, min, max, is_int, format)
        self.SLIDERS = [
            ("matte_band",    "EDGE WIDTH",   2,   32,   True,  "{:d}px"),
            ("matte_shift",   "IN/OUT RATIO", -12, 12,   True,  "{:+d}px"),
            ("matte_black",   "CLEAN BLACK",  0.0, 0.40, False, "{:.2f}"),
            ("matte_white",   "CLEAN WHITE",  0.60, 1.0, False, "{:.2f}"),
            ("matte_soften",  "BLUR",         0,   12,   True,  "{:d}px"),
            ("matte_consist", "CONSISTENCY",  0.0, 0.80, False, "{:.2f}"),
        ]

        os.makedirs("models", exist_ok=True)
        os.makedirs("masked", exist_ok=True)
        self.download_models()

    def download_models(self):
        if not os.path.exists(SAM2_CHECKPOINT):
            print(f"Downloading SAM 2 weights...")
            url = "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt"
            download_file(url, SAM2_CHECKPOINT)

        if not os.path.exists(YOLO_CHECKPOINT):
            print(f"Downloading YOLOv8m-seg weights...")
            url = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m-seg.pt"
            download_file(url, YOLO_CHECKPOINT)

    def load_models_safely(self):
        # Visual loading progress bar updates in-window
        self.progress_msg = "Loading SAM 2 on MPS GPU..."
        self.progress_pct = 0.20
        self.draw_and_show_progress()
        
        sam2_overrides = []
        if SAM2_IMAGE_SIZE != 1024:
            sam2_overrides.append(f"++model.image_size={SAM2_IMAGE_SIZE}")
            print(f"SAM2 working resolution overridden to {SAM2_IMAGE_SIZE}x{SAM2_IMAGE_SIZE}.")
        self.predictor = build_sam2_video_predictor(
            SAM2_CONFIG, SAM2_CHECKPOINT, device=DEVICE, hydra_overrides_extra=sam2_overrides
        )

        # Optional: run SAM2's image encoder as a CoreML model (fp16 on the GPU).
        # Falls back silently to the PyTorch encoder if disabled or unavailable.
        if USE_COREML_ENCODER:
            def _enc_progress(msg):
                self.progress_msg = f"CoreML encoder: {msg}"
                self.draw_and_show_progress()
            self.progress_msg = "Loading CoreML encoder..."
            self.progress_pct = 0.55
            self.draw_and_show_progress()
            self.coreml_encoder_active = enable_coreml_encoder(
                self.predictor, COREML_ENCODER_PATH, DEVICE,
                precision=COREML_ENCODER_PRECISION, progress_cb=_enc_progress,
            )
        else:
            self.coreml_encoder_active = False

        self.progress_msg = "Loading YOLOv8 segmenter..."
        self.progress_pct = 0.65
        self.draw_and_show_progress()
        
        self.yolo_model = YOLO(YOLO_CHECKPOINT)
        
        self.progress_msg = "AI Models Ready!"
        self.progress_pct = 1.00
        self.draw_and_show_progress()
        time.sleep(0.5)
        
        self.model_loaded = True
        self.progress_msg = ""
        self.progress_pct = 0.0

    def import_video_dialog(self):
        # Using 100% native macOS AppleScript choose file dialog (No Tkinter dependency, 0% crash rate)
        original_dir = os.path.abspath("original")
        if not os.path.exists(original_dir):
            os.makedirs(original_dir, exist_ok=True)
            
        applescript_cmd = f'osascript -e \'POSIX path of (choose file with prompt "Select Video File (Magic Mask Studio)" default location POSIX file "{original_dir}")\''
        
        video_path = None
        try:
            print("Opening native macOS AppleScript File Dialog...")
            proc = subprocess.run(applescript_cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

            if proc.returncode == 0:
                candidate = proc.stdout.strip()
                if candidate and os.path.exists(candidate):
                    video_path = candidate
            else:
                print("File selection canceled by user.")
        except Exception as e:
            print(f"Native macOS file dialog failed: {e}")
            return

        # Load the chosen video OUTSIDE the dialog try/except, so a load/GPU error
        # surfaces as itself instead of being mislabeled as a "dialog failed".
        if video_path:
            try:
                self.load_new_video(video_path)
            except Exception as e:
                import traceback
                print("ERROR loading video:")
                traceback.print_exc()
                self.progress_msg = f"LOAD ERROR: {str(e)[:40]}"
                self.progress_pct = 0.0
                self.is_tracking = False

    def load_new_video(self, video_path):
        self.video_path = video_path
        self.video_name = os.path.basename(video_path)
        
        # Render loading status immediately
        self.progress_msg = "Extracting video frames..."
        self.progress_pct = 0.1
        self.draw_and_show_progress()
        
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print("Error: Could not open video.")
            return
            
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        if self.fps <= 0:
            self.fps = 24.0
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.end_frame = self.total_frames - 1
        
        self.temp_frames_dir = f"temp_frames/{os.path.splitext(self.video_name)[0]}_540p"
        os.makedirs(self.temp_frames_dir, exist_ok=True)
        
        extracted_files = [f for f in os.listdir(self.temp_frames_dir) if f.endswith(".jpg")]
        if len(extracted_files) != self.total_frames:
            for idx in range(self.total_frames):
                ret, frame = cap.read()
                if not ret:
                    break
                frame_low = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
                cv2.imwrite(os.path.join(self.temp_frames_dir, f"{idx:05d}.jpg"), frame_low)
                
                if idx % 15 == 0:
                    self.progress_pct = idx / self.total_frames
                    self.progress_msg = f"Extracting frame {idx}/{self.total_frames}..."
                    self.draw_and_show_progress()
        cap.release()
        
        # Initialize video data structures
        self.sam_mask_cache = np.zeros((self.total_frames, 540, 960), dtype=bool)
        self.refined_frames.clear()
        
        self.yolo_masks_cache.clear()
        self.brush_masks_dict.clear()
        self._reset_incremental_bookkeeping()
        self.is_tracking = False  # safety: never carry a stuck tracking flag into a new video
        self.current_frame = 0
        self.start_frame = 0
        self.end_frame = self.total_frames - 1
        
        # Intercept tqdm print and show loading bar inside window
        self.progress_msg = "Initializing SAM 2 video state..."
        self.progress_pct = 0.90
        self.draw_and_show_progress()
        
        # Disable CPU state offloading on macOS Apple Silicon (MPS) to prevent PyTorch MPS memory corruption bugs,
        # but keep video features offloading enabled to avoid exceeding Metal contiguous buffer limits on long videos.
        offload_state_val = False if DEVICE.type == 'mps' else True
        with TqdmRedirector(self, "Caching frames"):
            self.inference_state = self.predictor.init_state(
                video_path=self.temp_frames_dir,
                offload_video_to_cpu=OFFLOAD_VIDEO_TO_CPU,
                offload_state_to_cpu=offload_state_val,
                async_loading_frames=False
            )
        
        self.progress_pct = 0.0
        self.progress_msg = ""
        self.video_loaded = True
        print(f"Video {self.video_name} loaded successfully!")

    def run_yolo_detection_on_frame(self, frame_idx):
        if frame_idx in self.yolo_masks_cache:
            return
            
        frame_path = os.path.join(self.temp_frames_dir, f"{frame_idx:05d}.jpg")
        img = cv2.imread(frame_path)
        results = self.yolo_model.predict(img, conf=0.15, device=DEVICE, verbose=False)
        
        detections = []
        result = results[0]
        if result.masks is not None:
            masks_data = result.masks.data.cpu().numpy()
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            names = result.names
            
            for i, (m_data, box, cls_id) in enumerate(zip(masks_data, boxes, classes)):
                mask_540p = cv2.resize(m_data, (960, 540), interpolation=cv2.INTER_NEAREST) > 0.5
                detections.append({
                    "track_id": i + 1,
                    "class_id": int(cls_id),
                    "class_name": names[int(cls_id)],
                    "box": box,
                    "mask": mask_540p
                })
        self.yolo_masks_cache[frame_idx] = detections

    def draw_and_show_progress(self):
        # render_frame draws the progress readout itself (deck row / boot screen).
        display_img = self.render_frame()
        cv2.imshow("Magic Mask Studio", display_img)
        cv2.waitKey(1)

    def flash(self, msg, seconds=3.0):
        """Show a transient notice over the video area (also printed to console)."""
        self.flash_msg = msg
        self.flash_until = time.time() + seconds
        print(msg)

    def add_click_refinement(self, x, y, is_positive):
        frame_idx = self.current_frame

        if not (self.start_frame <= frame_idx <= self.end_frame):
            self.flash(f"Frame {frame_idx} is outside IN/OUT [{self.start_frame}-{self.end_frame}] "
                       f"- it will NOT be tracked or exported.")

        # A click is pure YOLO auto-detect selection: the instance mask under the
        # click is merged in (left) or carved out (right). SAM never sees clicks --
        # it gets the composed mask at TRACK time. The brush covers everything
        # YOLO doesn't detect.
        self.yolo_click(frame_idx, x, y, is_positive)

    def yolo_click(self, frame_idx, x, y, is_positive):
        """The click handler: pure YOLO auto-detect selection, no SAM involved.

        The YOLOv8 instance mask under the click is merged into (left click) or
        subtracted from (right click) the frame's current mask -- which may be
        empty (initial selection) or already filled (tracked / flow-filled /
        brushed). Clicks that hit no detection do nothing; the brush covers
        those areas. The composed mask is stored as a mask keyframe
        (brush_masks_dict): this frame exports exactly as composed, and at
        SPACE it is fed to SAM2 as a mask prompt so SAM does the actual
        tracking and draws every other frame."""
        self.run_yolo_detection_on_frame(frame_idx)
        cx = max(0, min(959, int(x)))
        cy = max(0, min(539, int(y)))
        hit = None
        for det in self.yolo_masks_cache.get(frame_idx, []):
            if det["mask"][cy, cx]:
                hit = det
                break
        if hit is None:
            self.flash("No YOLO detection under the click - use the brush for this area.")
            return

        existing = self.sam_mask_cache[frame_idx]
        updated = (existing | hit["mask"]) if is_positive else (existing & ~hit["mask"])
        self.sam_mask_cache[frame_idx] = updated
        self.brush_masks_dict[frame_idx] = updated
        self.refined_frames.add(frame_idx)
        self.dirty_prompt_frames.add(frame_idx)  # next TRACK can re-run just from here on
        self._matte_prev_cache.clear()           # mask changed -> preview stale
        # Transient on-video ring so the user sees where the click landed.
        self.last_patch_click = (x, y, 1 if is_positive else 0, time.time())
        print(f"[Click] {'Added' if is_positive else 'Removed'} YOLO '{hit['class_name']}' "
              f"on frame {frame_idx}; mask kept as keyframe.")
        # No SAM work per click: the composed mask is registered with SAM2 at
        # TRACK time, and the main loop repaints within one tick.

    def draw_brush(self, x, y, is_erase, last_pos=None):
        frame_idx = self.current_frame
        # Warn once per stroke (stroke start = no last_pos yet) when painting a
        # frame the IN/OUT range excludes from tracking and export.
        if last_pos is None and not (self.start_frame <= frame_idx <= self.end_frame):
            self.flash(f"Frame {frame_idx} is outside IN/OUT [{self.start_frame}-{self.end_frame}] "
                       f"- it will NOT be tracked or exported.")
        # sam_mask_cache stores ONLY user-drawn additions (NOT seeded from YOLO).
        # The YOLO baseline is always rendered as a separate cyan layer underneath.
        current_mask_uint8 = self.sam_mask_cache[frame_idx].astype(np.uint8)
        
        color_val = 1 if not is_erase else 0
        cv2.circle(current_mask_uint8, (x, y), self.brush_radius, color_val, -1)
        if last_pos is not None:
            cv2.circle(current_mask_uint8, last_pos, self.brush_radius, color_val, -1)
            cv2.line(current_mask_uint8, last_pos, (x, y), color_val, 2 * self.brush_radius)
            
        updated_mask = current_mask_uint8 > 0

        self.sam_mask_cache[frame_idx] = updated_mask
        self.brush_masks_dict[frame_idx] = updated_mask
        self.refined_frames.add(frame_idx)
        self.dirty_prompt_frames.add(frame_idx)  # next TRACK can re-run just from here on
        self._matte_prev_cache.clear()           # mask changed -> preview stale

    def resync_sam2_state(self):
        if self.inference_state is None:
            return
            
        self.predictor.reset_state(self.inference_state)
        
        # 1. Register brush prompts (No snapping on current frame!)
        for f in sorted(self.brush_masks_dict.keys()):
            self.predictor.add_new_mask(self.inference_state, frame_idx=f, obj_id=1, mask=self.brush_masks_dict[f])
                
        # Force immediate window redraw to show the updated SAM preview in real-time
        if self.video_loaded:
            display_img = self.render_frame()
            cv2.imshow("Magic Mask Studio", display_img)
            cv2.waitKey(1)

    def clear_current_frame(self):
        f = self.current_frame
        # Removing a keyframe invalidates incremental re-track (the old
        # conditioning can only be dropped by a full reset + full re-track).
        if f in self.brush_masks_dict:
            self.force_full_track = True
        self.dirty_prompt_frames.discard(f)
        if f in self.brush_masks_dict: del self.brush_masks_dict[f]
        if f in self.refined_frames:
            self.refined_frames.remove(f)

        self.sam_mask_cache[f] = False
        self._matte_prev_cache.clear()
        self.resync_sam2_state()
        print(f"Cleared all prompts on frame {f}.")

    def _reset_incremental_bookkeeping(self):
        self.dirty_prompt_frames.clear()
        self.tracked_once = False
        self.force_full_track = False
        self.last_track_range = None

    def reset_all_states(self):
        self.brush_masks_dict = {}
        self.refined_frames.clear()
        self._reset_incremental_bookkeeping()
        self._matte_prev_cache.clear()
        self.matte_preview_mode = 0
        if self.sam_mask_cache is not None: self.sam_mask_cache.fill(False)
        if self.inference_state is not None:
            self.predictor.reset_state(self.inference_state)
        print("Reset complete. All frames cleared.")

    @staticmethod
    def _sam_frame_score(state, frame_idx):
        """Best-effort read of SAM2's per-frame object_score_logits for the given
        (state-local) frame index; > 0 means "object present". None if absent."""
        try:
            for obj_out in state["output_dict_per_obj"].values():
                out = (obj_out["non_cond_frame_outputs"].get(frame_idx)
                       or obj_out["cond_frame_outputs"].get(frame_idx))
                if out is not None:
                    s = out.get("object_score_logits")
                    if s is not None:
                        return float(s.max().item())
        except Exception:
            pass
        return None

    @staticmethod
    def _pick_first_loss(detectors):
        """(frame, reason) of the loss to report from per-direction detectors.
        The forward pass wins: its flag is the earliest playback frame where
        tracking went bad, which is where the user should intervene."""
        for dname in ("Forward", "Backward"):
            det = detectors.get(dname)
            if det is not None and det.first_lost is not None:
                return det.first_lost, f"{det.reason}; {dname.lower()} pass"
        return None, ""

    def _handle_track_finish(self, f_start, f_end, orig_current_frame, lost_frame, lost_reason):
        """Common post-TRACK bookkeeping: arm incremental re-track for the next
        SPACE, then either jump to the suspected lost frame or restore the view."""
        self.tracked_once = True
        self.force_full_track = False
        self.last_track_range = (f_start, f_end)
        self.dirty_prompt_frames.clear()
        self._matte_prev_cache.clear()  # every tracked mask is new -> previews stale
        if lost_frame is not None:
            self.current_frame = lost_frame
            nxt = max(f_start, lost_frame - REFINE_BACKTRACK)
            self.flash(f"Target may be LOST around frame {lost_frame} ({lost_reason}). "
                       f"Jumped here - fix the mask, next TRACK re-runs just [{nxt}-{f_end}].",
                       seconds=6.0)
            print(f"[LossDetect] Suspected loss at frame {lost_frame}: {lost_reason}. "
                  f"Jumped there; fix the mask and press SPACE to re-track [{nxt} -> {f_end}].")
        else:
            self.current_frame = orig_current_frame
        self.resync_sam2_state()  # final redraw with correct current-frame mask

    def _propagate_keyframes_with_flow(self, f_start, f_end, manual_prompt_frames):
        """Fast tracking: run SAM2 only on keyframes (every PROPAGATION_STRIDE frames,
        plus the range ends and every prompt frame), then fill the frames in between by
        warping the previous keyframe's mask with Gunnar Farneback optical flow.

        Uses a SEPARATE SAM2 state built on a keyframe-only temp folder, so
        self.inference_state (the full-video state used for interactive editing) is
        left untouched. On an incremental re-track, f_start is the narrowed track_lo
        (frames before it are never touched) and manual_prompt_frames only contains
        prompts inside [f_start, f_end]. Returns (first_lost_frame, reason) from the
        per-direction TrackLossDetectors -- (None, "") when tracking looked healthy."""
        stride = self.propagation_stride

        # 1. Keyframe set: strided frames + range ends + every prompt frame.
        keyframes = sorted(set(range(f_start, f_end + 1, stride)) | {f_start, f_end}
                           | set(manual_prompt_frames))
        kf_index = {orig: seq for seq, orig in enumerate(keyframes)}  # orig frame -> seq idx
        print(f"[Keyframe+Flow] {len(keyframes)} keyframes (stride {stride}) over [{f_start} -> {f_end}].")

        # 2. Materialize a keyframe-only folder with sequential names for SAM2.
        kf_dir = self.temp_frames_dir + "_kf"
        if os.path.isdir(kf_dir):
            shutil.rmtree(kf_dir, ignore_errors=True)
        os.makedirs(kf_dir, exist_ok=True)
        for seq, orig in enumerate(keyframes):
            shutil.copyfile(os.path.join(self.temp_frames_dir, f"{orig:05d}.jpg"),
                            os.path.join(kf_dir, f"{seq:05d}.jpg"))

        kf_state = None
        try:
            # 3. Separate SAM2 state on the keyframe video.
            self.progress_msg = "Init keyframe tracking state..."
            self.progress_pct = 0.0
            self.draw_and_show_progress()
            offload_state_val = False if DEVICE.type == 'mps' else True
            with TqdmRedirector(self, "Caching keyframes"):
                kf_state = self.predictor.init_state(
                    video_path=kf_dir,
                    offload_video_to_cpu=OFFLOAD_VIDEO_TO_CPU,
                    offload_state_to_cpu=offload_state_val,
                    async_loading_frames=False,
                )

            # 4. Register the manual prompts at their keyframe positions.
            self.predictor.reset_state(kf_state)
            for f in sorted(self.brush_masks_dict.keys()):
                if f in kf_index:
                    self.predictor.add_new_mask(kf_state, frame_idx=kf_index[f], obj_id=1,
                                                mask=self.brush_masks_dict[f])

            # 5. Propagate over keyframes (both directions); store masks at ORIGINAL indices.
            start_fwd = kf_index[min(manual_prompt_frames)]
            start_bwd = kf_index[max(manual_prompt_frames)]
            n_kf = len(keyframes)
            done = 0
            detectors = {}
            for reverse, start_seq in [(False, start_fwd), (True, start_bwd)]:
                det = TrackLossDetector()
                detectors["Backward" if reverse else "Forward"] = det
                for seq_idx, obj_ids, mask_logits in self.predictor.propagate_in_video(
                        kf_state, start_frame_idx=start_seq, reverse=reverse):
                    orig = keyframes[seq_idx]
                    mask = (mask_logits[0] > 0.0).cpu().numpy().squeeze()
                    self.sam_mask_cache[orig] = mask
                    self.refined_frames.add(orig)
                    det.update(orig, int(mask.sum()),
                               self._sam_frame_score(kf_state, seq_idx),
                               is_prompt=(orig in self.brush_masks_dict))
                    self.current_frame = orig
                    done += 1
                    self.progress_pct = min(1.0, done / max(1, n_kf))
                    self.progress_msg = f"SAM keyframes: {done}/{n_kf}"
                    self.draw_and_show_progress()
        finally:
            del kf_state
            gc.collect()
            if DEVICE.type == 'mps':
                torch.mps.empty_cache()
            if os.path.isdir(kf_dir):
                shutil.rmtree(kf_dir, ignore_errors=True)

        # 6. Fill the frames between consecutive keyframes. One-directional warping
        #    smears/lags as it approaches the next keyframe, so warp the LEFT keyframe
        #    mask forward AND the RIGHT keyframe mask backward, then cross-fade by
        #    distance. Both ends stay anchored to their crisp SAM2 masks.
        H, W = self.sam_mask_cache.shape[1], self.sam_mask_cache.shape[2]
        base_mx, base_my = np.meshgrid(np.arange(W), np.arange(H))
        base_mx = base_mx.astype(np.float32)
        base_my = base_my.astype(np.float32)

        def warp(mask_f32, gray_src, gray_dst):
            flow = cv2.calcOpticalFlowFarneback(gray_src, gray_dst, None,
                                                0.5, 3, 15, 3, 5, 1.2, 0)
            map_x = base_mx + flow[:, :, 0]
            map_y = base_my + flow[:, :, 1]
            return cv2.remap(mask_f32, map_x, map_y, cv2.INTER_LINEAR)

        gaps = [(a, b) for a, b in zip(keyframes, keyframes[1:]) if b - a > 1]
        total_fill = sum(b - a - 1 for a, b in gaps)
        filled = 0
        for a, b in gaps:
            gray_cache = {}

            def gray_of(idx):
                if idx not in gray_cache:
                    gray_cache[idx] = cv2.cvtColor(
                        cv2.imread(os.path.join(self.temp_frames_dir, f"{idx:05d}.jpg")),
                        cv2.COLOR_BGR2GRAY)
                return gray_cache[idx]

            # Forward warps of the left keyframe mask: a -> a+1 -> ... -> b-1
            fwd = {}
            m = self.sam_mask_cache[a].astype(np.float32) * 255.0
            for f in range(a + 1, b):
                m = warp(m, gray_of(f - 1), gray_of(f))
                fwd[f] = m
            # Backward warps of the right keyframe mask: b -> b-1 -> ... -> a+1
            bwd = {}
            m = self.sam_mask_cache[b].astype(np.float32) * 255.0
            for f in range(b - 1, a, -1):
                m = warp(m, gray_of(f + 1), gray_of(f))
                bwd[f] = m
            # Cross-fade by temporal distance and threshold back to a boolean mask.
            for f in range(a + 1, b):
                w_b = (f - a) / (b - a)  # 0 near left keyframe, 1 near right keyframe
                blended = (1.0 - w_b) * fwd[f] + w_b * bwd[f]
                self.sam_mask_cache[f] = blended > 127.0
                self.refined_frames.add(f)
                filled += 1
                self.current_frame = f
                self.progress_pct = min(1.0, filled / max(1, total_fill))
                self.progress_msg = f"Optical-flow fill: {filled}/{total_fill}"
                self.draw_and_show_progress()

        self.progress_pct = 0.0
        self.progress_msg = ""
        print("[Keyframe+Flow] Done.")
        return self._pick_first_loss(detectors)

    def run_propagation(self):
        self.is_tracking = True
        try:
            if self.inference_state is None:
                print("Error: Inference state is not initialized.")
                return
                
            f_start = self.start_frame
            f_end = self.end_frame
            orig_current_frame = self.current_frame

            if f_end < f_start:
                self.flash(f"OUT ({f_end}) is before IN ({f_start}) - fix the range first (I/O keys).")
                return

            # Find all frames that have manual edits (brush or clicks). The IN/OUT
            # range is a hard boundary: prompts outside it are ignored entirely, so
            # tracking started outside the range produces nothing.
            all_prompt_frames = sorted(list(self.brush_masks_dict.keys()))
            manual_prompt_frames = [f for f in all_prompt_frames if f_start <= f <= f_end]
            dropped_prompts = [f for f in all_prompt_frames if f not in manual_prompt_frames]

            if not all_prompt_frames:
                print("No manual prompts found. Please use brush or click to mark at least one frame before tracking.")
                return
            if not manual_prompt_frames:
                self.flash(f"All prompts are outside IN/OUT [{f_start}-{f_end}] - nothing tracked, nothing produced.")
                return
            if dropped_prompts:
                self.flash(f"Ignoring prompts outside IN/OUT [{f_start}-{f_end}]: frames {dropped_prompts}")

            # ---- Incremental re-track? Only after a completed TRACK of the SAME
            # range, when the only changes are new/edited keyframes (no keyframe
            # was deleted). Frames before (earliest change - REFINE_BACKTRACK)
            # keep their masks; SAM2 re-runs just [track_lo -> f_end].
            dirty_in_range = sorted(f for f in self.dirty_prompt_frames if f_start <= f <= f_end)
            track_lo = f_start
            incremental = (self.tracked_once and not self.force_full_track
                           and self.last_track_range == (f_start, f_end)
                           and bool(dirty_in_range))
            if incremental:
                track_lo = max(f_start, min(dirty_in_range) - REFINE_BACKTRACK)
                if track_lo <= f_start:
                    incremental = False  # nothing saved -- run the normal full pass
                    track_lo = f_start
            range_prompts = [f for f in manual_prompt_frames if track_lo <= f <= f_end]
            if incremental:
                print(f"[Incremental] Changed keyframes {dirty_in_range}: re-tracking only "
                      f"[{track_lo} -> {f_end}] (starting {REFINE_BACKTRACK} frames before the "
                      f"earliest change); frames {f_start}-{track_lo - 1} keep their masks.")
                self.flash(f"Incremental re-track [{track_lo}-{f_end}] - earlier frames untouched.")

            print(f"Running propagation with manual prompts at {range_prompts} over range [{track_lo} -> {f_end}]...")

            # Fast path: run SAM2 on keyframes only and fill the gaps with optical flow.
            if self.propagation_stride > 1:
                lost_frame, lost_reason = self._propagate_keyframes_with_flow(track_lo, f_end, range_prompts)
                self._handle_track_finish(f_start, f_end, orig_current_frame, lost_frame, lost_reason)
                return

            if incremental:
                # Forward-only from track_lo: SAM2 attends to conditioning frames in
                # both temporal directions, so the new keyframe also fixes the few
                # backtrack frames before it; nothing before track_lo is touched.
                dirs = [(False, "Forward")]
                start_forward_frame = track_lo
                start_backward_frame = track_lo  # unused in forward-only mode
                total_steps = max(0, f_end - track_lo)
            else:
                dirs = [(False, "Forward"), (True, "Backward")]
                start_forward_frame = min(range_prompts)
                start_backward_frame = max(range_prompts)
                total_steps = max(0, f_end - start_forward_frame) + max(0, start_backward_frame - f_start)

            if total_steps <= 0:
                print(f"Range requires no tracking. total_steps={total_steps}, start_forward={start_forward_frame}, start_backward={start_backward_frame}")
                return
                
            self.resync_sam2_state()
            step_counter = 0
            detectors = {}

            for reverse, dname in dirs:
                start_f = start_backward_frame if reverse else start_forward_frame
                if not reverse and start_f > f_end:
                    continue
                if reverse and start_f < f_start:
                    continue

                det = TrackLossDetector()
                detectors[dname] = det
                print(f"Propagating {dname} starting from frame {start_f}...")
                generator = self.predictor.propagate_in_video(
                    self.inference_state,
                    start_frame_idx=start_f,
                    reverse=reverse
                )
                for f_idx, obj_ids, mask_logits in generator:
                    if not reverse and f_idx > f_end:
                        break
                    if reverse and f_idx < f_start:
                        break
                    
                    # Double safety boundary check to strictly respect IO points
                    if not (f_start <= f_idx <= f_end):
                        continue
                        
                    mask = (mask_logits[0] > 0.0).cpu().numpy().squeeze()
                    self.sam_mask_cache[f_idx] = mask
                    self.refined_frames.add(f_idx)
                    det.update(f_idx, int(mask.sum()),
                               self._sam_frame_score(self.inference_state, f_idx),
                               is_prompt=(f_idx in self.brush_masks_dict))
                    print(f"  -> Tracked frame {f_idx} ({dname}) successfully")
                    
                    self.current_frame = f_idx  # Animate tracking live!
                    
                    step_counter += 1
                    self.progress_pct = min(1.0, step_counter / total_steps)
                    self.progress_msg = f"SAM Tracking {dname}: frame {f_idx}"
                    self.draw_and_show_progress()
                    
                    if f_idx % 30 == 0:
                        gc.collect()
                        if DEVICE.type == 'mps':
                            torch.mps.empty_cache()
                            
            self.progress_pct = 0.0
            self.progress_msg = ""
            lost_frame, lost_reason = self._pick_first_loss(detectors)
            self._handle_track_finish(f_start, f_end, orig_current_frame, lost_frame, lost_reason)
            print("\nPropagation finished successfully.")

        except Exception as e:
            import traceback
            print("ERROR IN PROPAGATION:")
            traceback.print_exc()
            # A partial run leaves unknown state behind -- make the next TRACK full.
            self.force_full_track = True
            self.progress_msg = f"ERROR: {str(e)[:30]}"
            self.progress_pct = 0.0
            self.draw_and_show_progress()
            time.sleep(2.0)
            
        finally:
            self.is_tracking = False
            gc.collect()
            if DEVICE.type == 'mps':
                torch.mps.empty_cache()

    def _guided_upscale(self, frame, alpha_or_mask, radius=8, eps=1e-4):
        """GPU guided filter: snap a low-res/linear alpha to the given frame's
        edges, at THAT frame's resolution (export passes the native-res frame,
        the live preview passes the 540p proxy)."""
        tgt_h, tgt_w = frame.shape[:2]
        frame_gpu = torch.from_numpy(frame).to(DEVICE)
        guide_gpu = (0.299 * frame_gpu[:, :, 2].float() +
                     0.587 * frame_gpu[:, :, 1].float() +
                     0.114 * frame_gpu[:, :, 0].float()).unsqueeze(0).unsqueeze(0) / 255.0
        src = torch.from_numpy(np.ascontiguousarray(alpha_or_mask, dtype=np.float32))
        src_gpu = src.to(DEVICE).unsqueeze(0).unsqueeze(0)
        if src_gpu.shape[-2:] != (tgt_h, tgt_w):
            src_gpu = F.interpolate(src_gpu, size=(tgt_h, tgt_w),
                                    mode='bilinear', align_corners=False)
        refined = guided_filter_pytorch(guide_gpu, src_gpu, radius=radius, eps=eps)
        return np.clip(refined[0, 0].float().cpu().numpy(), 0.0, 1.0)

    def _matte_params(self):
        """Current Matte Finesse slider values as a plain tuple (cache key)."""
        return (self.matte_band, self.matte_shift, self.matte_black,
                self.matte_white, self.matte_soften, self.matte_consist)

    def compute_frame_alpha(self, frame_bgr, mask_bool, use_matte,
                            consistency=0.0):
        """Full V5 matte for ONE frame at frame_bgr resolution (float32 0..1).

        use_matte=True : SAM2 mask -> trimap -> ViTMatte -> guided snap -> finesse
        use_matte=False: v4 path -- IN/OUT shift on the mask -> guided upscale
                         -> finesse (EDGE WIDTH / CONSISTENCY don't apply)."""
        if not np.any(mask_bool):
            return np.zeros(frame_bgr.shape[:2], np.float32)
        alpha = None
        if use_matte:
            alpha = self.matte_engine.alpha(
                frame_bgr, mask_bool, band=self.matte_band, shift=self.matte_shift,
                consistency=consistency)
            if alpha is not None and alpha.shape != frame_bgr.shape[:2]:
                alpha = cv2.resize(alpha, (frame_bgr.shape[1], frame_bgr.shape[0]),
                                   interpolation=cv2.INTER_LINEAR)
            if alpha is not None:
                alpha = self._guided_upscale(frame_bgr, alpha, radius=4)
        if alpha is None:  # matting off or engine failed -> classic path
            m8 = shift_mask(mask_bool.astype(np.uint8) * 255, self.matte_shift)
            alpha = self._guided_upscale(frame_bgr, m8.astype(np.float32) / 255.0)
        return finesse_alpha(alpha, self.matte_black, self.matte_white,
                             self.matte_soften)

    def _spawn_prores_writer(self, out_path):
        """Start ffmpeg eating raw RGBA64 frames on stdin -> ProRes 4444 .mov
        (10-bit yuva444p10le, straight alpha). Returns (proc, stderr_log) or
        (None, None) if the process can't be started -- callers must degrade,
        never crash. stderr goes to an anonymous temp file so a failure can be
        reported without ffmpeg's chatter hitting the console on success."""
        import tempfile
        cmd = ["ffmpeg", "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgba64le",
               "-s", f"{self.width}x{self.height}", "-r", f"{self.fps:.6f}",
               "-i", "-",
               "-c:v", "prores_ks", "-profile:v", "4444",
               "-pix_fmt", "yuva444p10le", "-vendor", "apl0",
               out_path]
        try:
            log = tempfile.TemporaryFile()
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                    stdout=log, stderr=subprocess.STDOUT)
            return proc, log
        except OSError as e:
            print(f"Could not start ffmpeg: {e}")
            return None, None

    def export_final_video(self):
        import queue
        import threading

        f_start, f_end = self.start_frame, self.end_frame
        if f_end < f_start:
            self.flash(f"OUT ({f_end}) is before IN ({f_start}) - fix the range first (I/O keys).")
            return

        self.is_tracking = True
        base_name = os.path.splitext(self.video_name)[0]
        os.makedirs("masked", exist_ok=True)
        # All outputs are full-length and frame-aligned with the source video.
        # The IN/OUT range only bounds WHERE masks may appear -- every frame
        # outside it is fully transparent/black, even if stray masks exist
        # there in the cache.
        matte_path = os.path.join("masked", f"matte_{base_name}.mp4")
        rgba_path = os.path.join("masked", f"rgba_{base_name}.mov")
        seq_dir = os.path.join("masked", f"{base_name}_matte")
        comp_path = os.path.join("masked", f"comp_{base_name}.mp4")

        # What to write (matte and/or comp) and which matte container.
        want_matte = self.export_outputs in ("matte", "both")
        want_comp = self.export_outputs in ("green", "both")
        fmt = self.export_format
        if want_matte and fmt == "prores4444" and shutil.which("ffmpeg") is None:
            self.flash("ffmpeg not found (brew install ffmpeg) - "
                       "exporting 8-bit MP4 matte instead.", 6.0)
            fmt = "mp4"

        # Decide the engine up front (downloads weights on very first use).
        use_matte = False
        if self.matte_enabled:
            def _cb(msg):
                self.progress_msg = msg[:60]
                self.draw_and_show_progress()
            self.progress_msg = "Loading ViTMatte engine..."
            self.progress_pct = 0.0
            self.draw_and_show_progress()
            use_matte = self.matte_engine.ensure_loaded(progress_cb=_cb)
            if not use_matte:
                self.flash("ViTMatte unavailable - exporting with the classic guided-filter matte.")
        self.matte_engine.reset_temporal()
        mode_txt = "ViTMatte" if use_matte else "guided-filter"
        print(f"Exporting {mode_txt} matte; masks confined to frames {f_start}-{f_end}...")

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print("Error opening original video.")
            self.is_tracking = False
            return

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_matte, ff_proc, ff_log = None, None, None
        if want_matte and fmt == "prores4444":
            ff_proc, ff_log = self._spawn_prores_writer(rgba_path)
            if ff_proc is None:  # which() found it but the spawn still failed
                self.flash("ffmpeg failed to start - "
                           "exporting 8-bit MP4 matte instead.", 6.0)
                fmt = "mp4"
        if want_matte and fmt == "png_seq":
            os.makedirs(seq_dir, exist_ok=True)
        if want_matte and fmt == "mp4":
            out_matte = cv2.VideoWriter(matte_path, fourcc, self.fps,
                                        (self.width, self.height), isColor=False)
        out_comp = None
        if want_comp:
            out_comp = cv2.VideoWriter(comp_path, fourcc, self.fps,
                                       (self.width, self.height), isColor=True)
        write_png = want_matte and fmt == "png_seq"
        # >8-bit alpha is kept only where a sink can use it (ProRes / PNG16).
        need_u16 = ff_proc is not None or write_png

        # ProRes queue items carry the full-res source frame as uint16 RGB, so
        # cap the buffer lower there to bound peak memory on 4K clips.
        write_queue = queue.Queue(maxsize=8 if ff_proc is not None else 30)
        ff_error = [None]  # writer-thread -> main-thread failure signal

        def writer():
            while True:
                item = write_queue.get()
                if item is None:
                    break
                idx, matte_u8, matte_u16, frame_rgb16, comp_bgr = item
                if out_matte is not None:
                    out_matte.write(matte_u8)
                if ff_proc is not None and ff_error[0] is None:
                    try:
                        rgba = np.dstack((frame_rgb16, matte_u16))
                        ff_proc.stdin.write(rgba.tobytes())
                    except (BrokenPipeError, OSError) as e:
                        # ffmpeg died mid-stream: remember why, stop feeding it,
                        # but keep the remaining sinks (comp/PNG) alive.
                        ff_error[0] = e
                if write_png:
                    cv2.imwrite(os.path.join(seq_dir, f"{idx:05d}.png"), matte_u16)
                if out_comp is not None and comp_bgr is not None:
                    out_comp.write(comp_bgr)
                write_queue.task_done()

        t_writer = threading.Thread(target=writer)
        t_writer.start()

        green = np.zeros((self.height, self.width, 3), np.float32)
        green[:] = (40, 190, 40)
        fmt_txt = ({"mp4": "MP4", "prores4444": "ProRes 4444",
                    "png_seq": "PNG16 seq"}[fmt] if want_matte else "comp only")

        try:
            black8 = np.zeros((self.height, self.width), dtype=np.uint8)
            black16 = (np.zeros((self.height, self.width), dtype=np.uint16)
                       if need_u16 else None)
            for idx in range(self.total_frames):
                ret, frame = cap.read()
                if not ret:
                    break

                in_range = f_start <= idx <= f_end and np.any(self.sam_mask_cache[idx])
                if in_range:
                    alpha = self.compute_frame_alpha(
                        frame, self.sam_mask_cache[idx], use_matte,
                        consistency=self.matte_consist)
                else:
                    # A gap breaks the CONSISTENCY chain on purpose: never blend
                    # across a range border or an empty frame.
                    self.matte_engine.reset_temporal()
                    alpha = None

                matte_u8 = None
                if out_matte is not None:
                    matte_u8 = ((alpha * 255.0 + 0.5).astype(np.uint8)
                                if alpha is not None else black8)
                matte_u16 = None
                if need_u16:
                    matte_u16 = ((alpha * 65535.0 + 0.5).astype(np.uint16)
                                 if alpha is not None else black16)
                frame_rgb16 = None
                if ff_proc is not None:
                    # ProRes frames keep the source RGB even outside IN/OUT
                    # (alpha 0 there) so the .mov can be slipped in an NLE.
                    # x257 is the exact 8->16-bit expansion (255 -> 65535).
                    frame_rgb16 = (cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                                   .astype(np.uint16) * 257)
                comp_bgr = None
                if out_comp is not None:
                    if alpha is not None:
                        a3 = alpha[..., None]
                        comp_bgr = (frame.astype(np.float32) * a3 +
                                    green * (1.0 - a3)).astype(np.uint8)
                    else:
                        comp_bgr = green.astype(np.uint8)
                write_queue.put((idx, matte_u8, matte_u16, frame_rgb16, comp_bgr))

                self.progress_pct = (idx + 1) / self.total_frames
                self.progress_msg = (f"Export [{mode_txt}/{fmt_txt}]: "
                                     f"{idx+1}/{self.total_frames}")
                self.draw_and_show_progress()

                if idx % 30 == 0:
                    gc.collect()
                    if DEVICE.type == 'mps':
                        torch.mps.empty_cache()
        except Exception as e:
            import traceback
            print("ERROR DURING EXPORT:")
            traceback.print_exc()
            self.progress_msg = f"EXPORT ERROR: {str(e)[:30]}"
        finally:
            # Always signal the writer thread to stop and release resources, even
            # if a frame raised mid-way -- otherwise the writer blocks forever.
            write_queue.put(None)
            t_writer.join()
            cap.release()
            if out_matte is not None:
                out_matte.release()
            if out_comp is not None:
                out_comp.release()
            ff_ok = False
            if ff_proc is not None:
                try:
                    ff_proc.stdin.close()
                except OSError:
                    pass
                rc = ff_proc.wait()
                ff_ok = rc == 0 and ff_error[0] is None
                if not ff_ok:
                    print(f"ffmpeg exited with code {rc} "
                          f"(pipe error: {ff_error[0]})")
                    if ff_log is not None:
                        ff_log.seek(0)
                        tail = ff_log.read().decode("utf-8", "replace").strip()
                        if tail:
                            print("ffmpeg said:\n" + tail[-400:])
                if ff_log is not None:
                    ff_log.close()
            self.is_tracking = False

        self.progress_pct = 0.0
        self.progress_msg = ""
        print("\nExporter complete!")
        saved = []
        if out_matte is not None:
            print(f"Saved {mode_txt} matte (frames {f_start}-{f_end}, "
                  f"black elsewhere): {matte_path}")
            saved.append("matte MP4")
        if ff_proc is not None and ff_ok:
            print(f"Saved ProRes 4444 RGBA .mov (RGB=source, alpha={mode_txt} "
                  f"matte, 10-bit): {rgba_path}")
            saved.append("ProRes 4444")
        if write_png:
            print(f"Saved 16-bit PNG matte sequence ({mode_txt}): "
                  f"{os.path.join(seq_dir, '%05d.png')}")
            saved.append("PNG16 seq")
        if out_comp is not None:
            print(f"Saved green-screen comp preview: {comp_path}")
            saved.append("comp MP4")
        if ff_proc is not None and not ff_ok:
            self.flash("ffmpeg failed - ProRes .mov is incomplete "
                       "(details in console).", 6.0)
        elif saved:
            self.flash("Exported " + " + ".join(saved) + " -> masked/",
                       seconds=5.0)

    # ------------------------------------------------------------------ UI kit
    def _hitbox(self, hid, x1, y1, x2, y2):
        """Register a clickable rect for this render pass."""
        self.hit[hid] = (x1, y1, x2, y2)
        return x1, y1, x2, y2

    def ui_button(self, img, hid, text, x1, y1, x2, y2, active=False,
                  style="tool", scale=0.36):
        """HUD button. Styles: 'tool' (cyan when active), 'primary' (filled
        cyan), 'ghost' (hairline outline), 'ghost-green', 'ghost-red'."""
        if hid is not None:
            self._hitbox(hid, x1, y1, x2, y2)
        fill, border, fg = C_PANEL2, C_LINE, C_TEXT_DIM
        if style == "primary" or (style == "tool" and active):
            fill, border, fg = C_ACCENT, C_ACCENT, (25, 18, 10)
        elif style == "ghost-green":
            fill, border, fg = C_PANEL, (72, 116, 30), C_GREEN
        elif style == "ghost-red":
            fill, border, fg = C_PANEL, (52, 46, 120), C_RED
        elif style == "ghost":
            fill, border, fg = C_PANEL, C_LINE, C_TEXT_DIM
        if active and style.startswith("ghost"):
            border = C_ACCENT
            fg = C_ACCENT
        cv2.rectangle(img, (x1, y1), (x2, y2), fill, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), border, 1)
        (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
        hud_text(img, text, (x1 + (x2 - x1 - tw) // 2, y1 + (y2 - y1 + th) // 2),
                 scale, fg)

    def ui_section(self, img, title, x, y, w):
        """Small section header: accent tick + spaced title + hairline."""
        cv2.rectangle(img, (x, y - 7), (x + 3, y + 1), C_ACCENT_DIM, -1)
        hud_text(img, title, (x + 10, y), 0.34, C_TEXT_DIM)
        (tw, _), _ = cv2.getTextSize(title, FONT, 0.34, 1)
        cv2.line(img, (x + 16 + tw, y - 3), (x + w, y - 3), C_LINE, 1)

    def ui_slider(self, img, sid, label, x, y, w, vmin, vmax, is_int, fmt):
        """One Matte Finesse slider row (label / value / track / knob) and its
        hitbox (the track strip, generous vertical pad for grabbing)."""
        val = getattr(self, sid)
        hud_text(img, label, (x, y + 10), 0.32, C_TEXT_DIM)
        vtxt = fmt.format(int(val) if is_int else val)
        (tw, _), _ = cv2.getTextSize(vtxt, FONT, 0.32, 1)
        hud_text(img, vtxt, (x + w - tw, y + 10), 0.32, C_ACCENT)
        ty = y + 20
        cv2.rectangle(img, (x, ty), (x + w, ty + 3), C_PANEL2, -1)
        t = (float(val) - vmin) / (vmax - vmin)
        t = min(1.0, max(0.0, t))
        kx = x + int(round(t * w))
        cv2.rectangle(img, (x, ty), (kx, ty + 3), C_ACCENT_DIM, -1)
        cv2.rectangle(img, (kx - 3, ty - 5), (kx + 3, ty + 8), C_ACCENT, -1)
        self._hitbox(f"slider:{sid}", x - 4, y + 8, x + w + 4, ty + 12)

    def _slider_from_x(self, sid, x):
        """Map a mouse x to the slider's value and store it."""
        for s_id, _lbl, vmin, vmax, is_int, _f in self.SLIDERS:
            if s_id != sid:
                continue
            hx1, _, hx2, _ = self.hit[f"slider:{sid}"]
            tx1, tx2 = hx1 + 4, hx2 - 4  # undo the grab padding
            t = (x - tx1) / float(max(1, tx2 - tx1))
            t = min(1.0, max(0.0, t))
            val = vmin + t * (vmax - vmin)
            setattr(self, s_id, int(round(val)) if is_int else round(val, 3))
            return

    # --- Brush magnifier (loupe) ---
    MAG_VIEW = 180  # loupe box size in px (shows MAG_VIEW / loupe_zoom source px)

    def _render_loupe(self, img, ring_color, show_brush_ring=True):
        """Build the cursor-following magnifier: a MAG_VIEW x MAG_VIEW patch
        showing a loupe_zoom x nearest-neighbor zoom of the area under the
        cursor (composited with whatever is on screen -- mask overlays or the
        matte preview), plus a center cross and, in brush mode, the scaled
        brush ring. Z cycles loupe_zoom through 1 (off) / 2 / 3 / 5 in ANY
        mode. Must be called BEFORE the 1px cursor ring is drawn on `img` so
        the zoomed view stays clean. Returns (patch, paste_x, paste_y)."""
        zoom, view = self.loupe_zoom, self.MAG_VIEW
        half_src = view // (2 * zoom)
        cx, cy = self.mouse_pos
        H, W = img.shape[:2]

        # Crop around the cursor; pad with dark gray so the cursor stays centered
        # even at the image borders.
        x0, y0 = cx - half_src, cy - half_src
        x1, y1 = cx + half_src, cy + half_src
        crop = img[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
        pad_t, pad_l = max(0, -y0), max(0, -x0)
        pad_b, pad_r = max(0, y1 - H), max(0, x1 - W)
        if pad_t or pad_b or pad_l or pad_r:
            crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r,
                                      cv2.BORDER_CONSTANT, value=(25, 25, 25))
        patch = cv2.resize(crop, (view, view), interpolation=cv2.INTER_NEAREST)

        center = (view // 2, view // 2)
        if show_brush_ring:
            ring_r = min(self.brush_radius * zoom, view // 2 - 2)
            cv2.circle(patch, center, ring_r, ring_color, 1)
        cv2.drawMarker(patch, center, (255, 255, 255), cv2.MARKER_CROSS, 7, 1)
        cv2.rectangle(patch, (0, 0), (view - 1, view - 1), C_ACCENT_DIM, 1)
        cv2.putText(patch, f"{zoom}x", (view - 30, view - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_ACCENT, 1)

        # Float near the cursor: above-right by default, flipping sides so the
        # loupe never covers the brush tip and always stays inside the video area.
        lx = cx + 28
        if lx + view > W:
            lx = cx - 28 - view
        ly = cy - 28 - view
        if ly < 0:
            ly = cy + 28
        lx = max(0, min(W - view, lx))
        ly = max(0, min(H - view, ly))
        return patch, lx, ly

    def render_frame(self):
        """Compose the full 1280x720 HUD canvas (and rebuild the hitbox map)."""
        self.hit = {}
        canvas = np.zeros((UI_H, UI_W, 3), dtype=np.uint8)
        canvas[:] = C_BG

        if not self.model_loaded:
            self._draw_center_screen(canvas, welcome=False)
            return canvas
        if not self.video_loaded:
            self._draw_center_screen(canvas, welcome=True)
            return canvas

        frame_idx = self.current_frame
        canvas[0:VIDEO_H, 0:VIDEO_W] = self._draw_video_area(frame_idx)
        self._draw_sidebar(canvas, frame_idx)
        self._draw_deck(canvas, frame_idx)
        return canvas

    def _draw_center_screen(self, canvas, welcome):
        """Boot / welcome screens share the same HUD centerpiece."""
        hud_brackets(canvas, 24, 24, UI_W - 25, UI_H - 25, arm=28, color=C_LINE_HI)
        cv2.line(canvas, (UI_W // 2 - 240, 250), (UI_W // 2 + 240, 250), C_LINE, 1)
        title = "MAGIC MASK STUDIO"
        (tw, _), _ = cv2.getTextSize(title, FONT, 1.05, 2)
        hud_text(canvas, title, ((UI_W - tw) // 2, 302), 1.05, C_TEXT, 2)
        sub = "V5 / SAM2 TRACKING + VITMATTE MATTE FINESSE"
        (tw, _), _ = cv2.getTextSize(sub, FONT, 0.42, 1)
        hud_text(canvas, sub, ((UI_W - tw) // 2, 332), 0.42, C_ACCENT)
        cv2.line(canvas, (UI_W // 2 - 240, 352), (UI_W // 2 + 240, 352), C_LINE, 1)

        if welcome:
            self.ui_button(canvas, "import", "IMPORT VIDEO FILE",
                           UI_W // 2 - 150, 400, UI_W // 2 + 150, 448,
                           style="primary", scale=0.46)
            hint = "MP4 / MOV / AVI -- opens the native macOS file dialog"
            (tw, _), _ = cv2.getTextSize(hint, FONT, 0.36, 1)
            hud_text(canvas, hint, ((UI_W - tw) // 2, 484), 0.36, C_TEXT_DIM)
        else:
            msg = self.progress_msg or "LOADING AI MODELS..."
            (tw, _), _ = cv2.getTextSize(msg, FONT, 0.38, 1)
            hud_text(canvas, msg, ((UI_W - tw) // 2, 412), 0.38, C_TEXT_DIM)
            bx1, bx2 = UI_W // 2 - 210, UI_W // 2 + 210
            cv2.rectangle(canvas, (bx1, 428), (bx2, 442), C_PANEL2, -1)
            cv2.rectangle(canvas, (bx1, 428), (bx2, 442), C_LINE, 1)
            fill = int((bx2 - bx1) * min(1.0, max(0.0, self.progress_pct)))
            if fill > 0:
                cv2.rectangle(canvas, (bx1, 428), (bx1 + fill, 442), C_ACCENT, -1)
            hud_text(canvas, f"{int(self.progress_pct * 100):3d}%", (bx2 + 12, 440),
                     0.38, C_ACCENT)

        foot = "LOCAL / PRIVATE / APPLE SILICON OPTIMIZED"
        (tw, _), _ = cv2.getTextSize(foot, FONT, 0.32, 1)
        hud_text(canvas, foot, ((UI_W - tw) // 2, UI_H - 44), 0.32, C_TEXT_FAINT)

    def _get_preview_alpha(self, frame_idx, frame540):
        """Cached Matte Finesse alpha for the on-screen 540p preview, or None
        (no mask / already computing). Heavy: ~0.5-2 s once per frame+params."""
        sam_mask = self.sam_mask_cache[frame_idx]
        if not np.any(sam_mask):
            return None
        key = (frame_idx, self.matte_enabled) + self._matte_params()
        cached = self._matte_prev_cache.get(key)
        if cached is not None:
            return cached
        if self._preview_busy:
            return None
        self._preview_busy = True
        # is_tracking also blocks the mouse callback, so a mid-compute click
        # can't mutate masks/params under us (waitKey pumps events).
        self.is_tracking = True
        try:
            self.flash("Computing matte preview... (first use downloads ~100 MB)"
                       if self.matte_enabled and not self.matte_engine.loaded
                       else "Computing matte preview...", seconds=1.5)
            self.draw_and_show_progress()  # guarded by _preview_busy: no recursion
            use_matte = self.matte_enabled and self.matte_engine.ensure_loaded()
            self.matte_engine.reset_temporal()
            alpha = self.compute_frame_alpha(frame540, sam_mask, use_matte,
                                             consistency=0.0)
            self._matte_prev_cache[key] = alpha
            return alpha
        finally:
            self._preview_busy = False
            self.is_tracking = False

    def _draw_video_area(self, frame_idx):
        """The 960x540 viewport: video + mask overlays, or the matte preview."""
        frame_path = os.path.join(self.temp_frames_dir, f"{frame_idx:05d}.jpg")
        img = cv2.imread(frame_path)
        if img is None:
            img = np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
            img[:] = C_PANEL

        sam_mask = self.sam_mask_cache[frame_idx]
        preview = None
        # No preview while a slider is being dragged (each value would cost a
        # ViTMatte pass) or while tracking/exporting (the export owns the matte
        # engine's temporal state).
        if (self.matte_preview_mode > 0 and self.active_slider is None
                and not self.is_tracking):
            preview = self._get_preview_alpha(frame_idx, img)
            if preview is None and not np.any(sam_mask):
                self.matte_preview_mode = 0  # nothing to preview on this frame

        if preview is not None:
            if self.matte_preview_mode == 1:  # green-screen comp
                a3 = preview[..., None]
                green = np.zeros_like(img)
                green[:] = (40, 190, 40)
                img = (img.astype(np.float32) * a3 +
                       green.astype(np.float32) * (1.0 - a3)).astype(np.uint8)
                badge = "MATTE PREVIEW / COMP"
            else:                              # raw alpha
                img = cv2.cvtColor((np.clip(preview, 0, 1) * 255).astype(np.uint8),
                                   cv2.COLOR_GRAY2BGR)
                badge = "MATTE PREVIEW / ALPHA"
            eng = "VITMATTE" if (self.matte_enabled and self.matte_engine.loaded) else "GUIDED"
            chip = f"{badge} [{eng}]"
            (tw, th), _ = cv2.getTextSize(chip, FONT, 0.38, 1)
            cv2.rectangle(img, (VIDEO_W - tw - 26, 10), (VIDEO_W - 8, 16 + th + 10),
                          (25, 18, 10), -1)
            cv2.rectangle(img, (VIDEO_W - tw - 26, 10), (VIDEO_W - 8, 16 + th + 10),
                          C_ACCENT_DIM, 1)
            hud_text(img, chip, (VIDEO_W - tw - 17, 12 + th + 4), 0.38, C_ACCENT)
        else:
            # Tracked / composed mask overlay (magenta)
            if frame_idx in self.refined_frames and np.any(sam_mask):
                overlay = img.copy()
                overlay[sam_mask] = C_MAGENTA
                cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)

            # AUTO tool: YOLO instances as HUD boxes; the one under the cursor
            # lights up (that's what a click will add/remove).
            if self.tool_mode == "auto" and self.yolo_model is not None:
                self.run_yolo_detection_on_frame(frame_idx)
                dets = self.yolo_masks_cache.get(frame_idx, [])
                hover = None
                if self.mouse_over_video:
                    mx = min(VIDEO_W - 1, max(0, self.mouse_pos[0]))
                    my = min(VIDEO_H - 1, max(0, self.mouse_pos[1]))
                    for det in dets:
                        if det["mask"][my, mx]:
                            hover = det
                            break
                if hover is not None:
                    tint = img.copy()
                    tint[hover["mask"]] = C_ACCENT
                    cv2.addWeighted(tint, 0.22, img, 0.78, 0, img)
                for det in dets:
                    x1, y1, x2, y2 = map(int, det["box"])
                    on = det is hover
                    cv2.rectangle(img, (x1, y1), (x2, y2),
                                  C_ACCENT if on else C_LINE_HI, 1)
                    hud_text(img, det["class_name"].upper(), (x1 + 4, max(12, y1 + 14)),
                             0.34, C_ACCENT if on else C_TEXT_DIM)
                # Transient ring where the last click-select landed (fades ~1.2 s)
                if self.last_patch_click is not None:
                    px, py, plabel, pt_time = self.last_patch_click
                    if time.time() - pt_time < 1.2:
                        color = C_ACCENT if plabel == 1 else C_RED
                        cv2.circle(img, (int(px), int(py)), 7, color, 2)
                        cv2.circle(img, (int(px), int(py)), 9, (255, 255, 255), 1)

        # Cursor-following loupe -- available in EVERY mode (incl. the matte
        # preview) so exported-edge quality can be inspected up close. The
        # crop is grabbed BEFORE the brush cursor ring is drawn so the zoomed
        # view stays clean; the patch is pasted after so it sits on top.
        brush_color = (255, 255, 255)
        if self.mouse_pressed and self.tool_mode == "brush":
            brush_color = C_GREEN if self.brush_type == "add" else C_RED
        loupe = None
        if self.loupe_zoom > 1 and self.mouse_over_video:
            loupe = self._render_loupe(img, brush_color,
                                       show_brush_ring=self.tool_mode == "brush")
        if self.tool_mode == "brush":
            cv2.circle(img, self.mouse_pos, self.brush_radius, brush_color, 1)
        if loupe is not None:
            patch, lx, ly = loupe
            img[ly:ly + patch.shape[0], lx:lx + patch.shape[1]] = patch

        # Transient notices (e.g. "prompt outside IN/OUT range")
        if self.flash_msg and time.time() < self.flash_until:
            (tw, th), _ = cv2.getTextSize(self.flash_msg, FONT, 0.42, 1)
            cv2.rectangle(img, (8, 8), (min(VIDEO_W - 8, 8 + tw + 18), 8 + th + 14),
                          (25, 18, 10), -1)
            cv2.line(img, (8, 8), (8, 8 + th + 14), C_AMBER, 2)
            hud_text(img, self.flash_msg, (18, 8 + th + 6), 0.42, C_AMBER)

        hud_brackets(img, 6, 6, VIDEO_W - 7, VIDEO_H - 7, arm=16, color=C_ACCENT_DIM)
        return img

    def _draw_sidebar(self, canvas, frame_idx):
        """Right tool rail: header, TOOLS, TRACK, MATTE FINESSE, OUTPUT."""
        x0 = VIDEO_W
        cv2.rectangle(canvas, (x0, 0), (UI_W - 1, UI_H - 1), C_PANEL, -1)
        cv2.line(canvas, (x0, 0), (x0, UI_H), C_LINE_HI, 1)
        X = x0 + 16
        R = UI_W - 16
        W = R - X

        hud_text(canvas, "MAGIC MASK", (X, 30), 0.62, C_TEXT, 2)
        hud_text(canvas, "STUDIO / V5 MATTE", (X, 50), 0.36, C_ACCENT)
        badges = [("MPS" if DEVICE.type == "mps" else "CPU",
                   C_GREEN if DEVICE.type == "mps" else C_AMBER),
                  ("CML", C_GREEN if getattr(self, "coreml_encoder_active", False) else C_TEXT_FAINT),
                  ("VIT", C_RED if self.matte_engine.error else
                          (C_GREEN if self.matte_engine.loaded else C_TEXT_FAINT))]
        bx = R
        for name, color in reversed(badges):
            (tw, _), _ = cv2.getTextSize(name, FONT, 0.3, 1)
            bx -= tw
            hud_text(canvas, name, (bx, 68), 0.3, color)
            cv2.circle(canvas, (bx - 8, 64), 2, color, -1)
            bx -= 22
        cv2.line(canvas, (X, 80), (R, 80), C_LINE, 1)

        # TOOLS
        self.ui_section(canvas, "TOOLS", X, 100, W)
        self.ui_button(canvas, "auto", "AUTO / YOLO", X, 112, X + 136, 142,
                       active=self.tool_mode == "auto")
        self.ui_button(canvas, "brush", "BRUSH", R - 136, 112, R, 142,
                       active=self.tool_mode == "brush")
        hud_text(canvas, f"SIZE {self.brush_radius}px / WHEEL RESIZE / Z LOUPE",
                 (X, 160), 0.3, C_TEXT_FAINT)

        # TRACK
        self.ui_section(canvas, "TRACK", X, 180, W)
        self.ui_button(canvas, "run_track", "RUN TRACK  [SPACE]", X, 192, R, 226,
                       style="primary", scale=0.42)
        self.ui_button(canvas, "stride", f"STRIDE {self.propagation_stride}",
                       X, 234, X + 136, 262)
        self.ui_button(canvas, "set_in", "IN", R - 136, 234, R - 72, 262)
        self.ui_button(canvas, "set_out", "OUT", R - 64, 234, R, 262)
        hud_text(canvas, f"RANGE {self.start_frame:04d} - {self.end_frame:04d}",
                 (X, 280), 0.3, C_TEXT_FAINT)

        # MATTE FINESSE
        self.ui_section(canvas, "MATTE FINESSE", X, 300, W)
        if self.matte_engine.error:
            eng_label, eng_style = "VITMATTE ERR", "ghost-red"
        else:
            eng_label = "VITMATTE ON" if self.matte_enabled else "VITMATTE OFF"
            eng_style = "ghost-green" if self.matte_enabled else "ghost"
        self.ui_button(canvas, "matte_toggle", eng_label, X, 312, X + 136, 340,
                       style=eng_style)
        pvw = {0: "PVW OFF", 1: "PVW COMP", 2: "PVW ALPHA"}[self.matte_preview_mode]
        self.ui_button(canvas, "matte_preview", pvw + " [M]", R - 136, 312, R, 340,
                       active=self.matte_preview_mode > 0, style="ghost")
        y = 356
        for sid, label, vmin, vmax, is_int, fmt in self.SLIDERS:
            self.ui_slider(canvas, sid, label, X, y, W, vmin, vmax, is_int, fmt)
            y += 34

        # OUTPUT
        self.ui_section(canvas, "OUTPUT", X, 572, W)
        fmt_lbl = {"mp4": "FMT MP4", "prores4444": "FMT PRORES",
                   "png_seq": "FMT PNG16"}[self.export_format]
        self.ui_button(canvas, "export_format", fmt_lbl, X, 582, X + 136, 608,
                       style="ghost", scale=0.32,
                       active=self.export_format != "mp4")
        out_lbl = {"both": "MATTE+COMP", "matte": "MATTE ONLY",
                   "green": "COMP ONLY"}[self.export_outputs]
        self.ui_button(canvas, "export_outputs", out_lbl, R - 136, 582, R, 608,
                       style="ghost", scale=0.32,
                       active=self.export_outputs != "both")
        self.ui_button(canvas, "export", "EXPORT  [ENTER]", X, 616, R, 646,
                       style="ghost-green", scale=0.4)
        self.ui_button(canvas, "clear", "CLEAR FRAME [C]", X, 654, X + 136, 680,
                       style="ghost")
        self.ui_button(canvas, "reset", "RESET ALL [R]", R - 136, 654, R, 680,
                       style="ghost-red")

        hud_text(canvas, "TAB TOOL / SPACE TRACK / M PREVIEW / I-O RANGE",
                 (X, 690), 0.28, C_TEXT_FAINT)
        hud_text(canvas, "S STRIDE / Z LOUPE / ,. STEP / P PLAY / ESC QUIT",
                 (X, 706), 0.28, C_TEXT_FAINT)

    def _draw_deck(self, canvas, frame_idx):
        """Bottom deck: transport row, timeline, IN/OUT labels, progress row."""
        y0 = VIDEO_H
        cv2.rectangle(canvas, (0, y0), (VIDEO_W - 1, UI_H - 1), C_PANEL, -1)
        cv2.line(canvas, (0, y0), (VIDEO_W, y0), C_LINE_HI, 1)

        self.ui_button(canvas, "play", "PAUSE" if self.is_playing else "PLAY",
                       16, 552, 96, 582, active=self.is_playing)
        self.ui_button(canvas, "step_back", "<", 104, 552, 134, 582)
        self.ui_button(canvas, "step_fwd", ">", 140, 552, 170, 582)
        hud_text(canvas, f"F {frame_idx:04d} / {self.total_frames - 1:04d}",
                 (190, 572), 0.46, C_TEXT)
        hud_text(canvas, f"{self.fps:.0f} FPS", (356, 572), 0.34, C_TEXT_DIM)
        ttxt = {None: "TOOL --", "auto": "TOOL AUTO", "brush": "TOOL BRUSH"}[self.tool_mode]
        tcol = {None: C_TEXT_FAINT, "auto": C_ACCENT, "brush": C_GREEN}[self.tool_mode]
        (tw, _), _ = cv2.getTextSize(ttxt, FONT, 0.36, 1)
        hud_text(canvas, ttxt, (VIDEO_W - 16 - tw, 572), 0.36, tcol)
        if self.loupe_zoom > 1:
            ltxt = f"LOUPE {self.loupe_zoom}x"
            (lw, _), _ = cv2.getTextSize(ltxt, FONT, 0.36, 1)
            hud_text(canvas, ltxt, (VIDEO_W - 16 - tw - 24 - lw, 572), 0.36, C_ACCENT)

        # Timeline
        tl_x, tl_w, tl_y, tl_h = 50, 860, 596, 22
        self._hitbox("timeline", tl_x, tl_y - 6, tl_x + tl_w, tl_y + tl_h + 6)
        cv2.rectangle(canvas, (tl_x, tl_y), (tl_x + tl_w, tl_y + tl_h), C_PANEL2, -1)
        if self.total_frames > 1:
            denom = self.total_frames - 1

            def fx(f):
                return tl_x + int(round(f / denom * tl_w))

            cv2.rectangle(canvas, (fx(self.start_frame), tl_y),
                          (fx(self.end_frame), tl_y + tl_h), (58, 44, 26), -1)
            has_sam = np.array([f in self.refined_frames for f in range(self.total_frames)]) & \
                      np.any(self.sam_mask_cache.reshape(self.total_frames, -1), axis=1)
            for f in np.nonzero(has_sam)[0]:
                f = int(f)
                in_r = self.start_frame <= f <= self.end_frame
                color = C_ACCENT_DIM if in_r else tuple(int(c * 0.35) for c in C_ACCENT_DIM)
                x1 = fx(f)
                x2 = max(x1 + 1, fx(f + 1))
                cv2.rectangle(canvas, (x1, tl_y + 3), (x2, tl_y + tl_h - 3), color, -1)
            for f in self.brush_masks_dict.keys():
                x = fx(f)
                cv2.rectangle(canvas, (x, tl_y), (x + 1, tl_y + tl_h), C_MAGENTA, -1)
            for f, d in ((self.start_frame, 1), (self.end_frame, -1)):
                x = fx(f)
                cv2.line(canvas, (x, tl_y - 4), (x, tl_y + tl_h + 4), C_AMBER, 1)
                cv2.line(canvas, (x, tl_y - 4), (x + d * 6, tl_y - 4), C_AMBER, 1)
                cv2.line(canvas, (x, tl_y + tl_h + 4), (x + d * 6, tl_y + tl_h + 4), C_AMBER, 1)
            cx = fx(self.current_frame)
            cv2.line(canvas, (cx, tl_y - 5), (cx, tl_y + tl_h + 5), (255, 255, 255), 1)
            cv2.drawMarker(canvas, (cx, tl_y - 8), C_ACCENT, cv2.MARKER_TRIANGLE_DOWN, 8, 1)

        hud_text(canvas, f"IN {self.start_frame:04d}", (tl_x, 640), 0.32, C_AMBER)
        out_t = f"OUT {self.end_frame:04d}"
        (tw, _), _ = cv2.getTextSize(out_t, FONT, 0.32, 1)
        hud_text(canvas, out_t, (tl_x + tl_w - tw, 640), 0.32, C_AMBER)
        hint = self._context_hint()
        (tw, _), _ = cv2.getTextSize(hint, FONT, 0.3, 1)
        hud_text(canvas, hint, (max(150, (VIDEO_W - tw) // 2), 640), 0.3, C_TEXT_FAINT)

        if self.progress_msg:
            hud_text(canvas, self.progress_msg[:80], (tl_x, 668), 0.34, C_TEXT_DIM)
            bx1, bx2 = tl_x, tl_x + 700
            cv2.rectangle(canvas, (bx1, 678), (bx2, 690), C_PANEL2, -1)
            cv2.rectangle(canvas, (bx1, 678), (bx2, 690), C_LINE, 1)
            fill = int((bx2 - bx1) * min(1.0, max(0.0, self.progress_pct)))
            if fill > 0:
                cv2.rectangle(canvas, (bx1, 678), (bx1 + fill, 690), C_ACCENT, -1)
            hud_text(canvas, f"{int(self.progress_pct * 100):3d}%", (bx2 + 12, 689),
                     0.36, C_ACCENT)
        else:
            hud_text(canvas, self._deck_status(), (tl_x, 668), 0.3, C_TEXT_FAINT)

    def _context_hint(self):
        if self.tool_mode == "brush":
            return "L-DRAG PAINT / R-DRAG ERASE / WHEEL SIZE"
        if self.tool_mode == "auto":
            return "L-CLICK ADD INSTANCE / R-CLICK REMOVE"
        return "PICK A TOOL, COMPOSE A KEYFRAME, THEN SPACE"

    def _deck_status(self):
        kf = len(self.brush_masks_dict)
        eng = "VITMATTE" if (self.matte_enabled and not self.matte_engine.error) else "GUIDED FILTER"
        inc = "INCREMENTAL READY" if (self.tracked_once and not self.force_full_track) else "FULL TRACK"
        return f"KEYFRAMES {kf} / {inc} / EXPORT ENGINE {eng}"

    def _hit_test(self, hid, x, y):
        r = self.hit.get(hid)
        return r is not None and r[0] <= x <= r[2] and r[1] <= y <= r[3]

    def _which_hit(self, x, y):
        for hid, r in self.hit.items():
            if hid.startswith("slider:") or hid == "timeline":
                continue
            if r[0] <= x <= r[2] and r[1] <= y <= r[3]:
                return hid
        return None

    def _scrub_to(self, x):
        r = self.hit.get("timeline")
        if r is None or self.total_frames < 2:
            return
        pct = (x - r[0]) / float(max(1, r[2] - r[0]))
        self.current_frame = max(0, min(self.total_frames - 1,
                                        int(round(pct * (self.total_frames - 1)))))

    def _paint_tick(self):
        """Immediate redraw during drag interactions (macOS needs the pump)."""
        display_img = self.render_frame()
        cv2.imshow("Magic Mask Studio", display_img)
        cv2.waitKey(1)

    def _on_button(self, hid):
        """Dispatch a sidebar/deck button by hitbox id."""
        if hid == "auto":
            self.tool_mode = "auto" if self.tool_mode != "auto" else None
        elif hid == "brush":
            self.tool_mode = "brush" if self.tool_mode != "brush" else None
        elif hid == "play":
            self.is_playing = not self.is_playing
        elif hid == "step_back":
            self.is_playing = False
            self.current_frame = max(0, self.current_frame - 1)
        elif hid == "step_fwd":
            self.is_playing = False
            self.current_frame = min(self.total_frames - 1, self.current_frame + 1)
        elif hid == "stride":
            self._cycle_stride()
        elif hid == "set_in":
            self.start_frame = self.current_frame
            print(f"IN point set to frame {self.start_frame}")
        elif hid == "set_out":
            self.end_frame = self.current_frame
            print(f"OUT point set to frame {self.end_frame}")
        elif hid == "run_track":
            self.run_propagation()
        elif hid == "matte_toggle":
            self.matte_enabled = not self.matte_enabled
            self.flash("Matte engine: " +
                       ("ViTMatte (learned alpha)" if self.matte_enabled
                        else "guided filter (classic)"))
        elif hid == "matte_preview":
            self._cycle_preview()
        elif hid == "export_format":
            self._cycle_export_format()
        elif hid == "export_outputs":
            self._cycle_export_outputs()
        elif hid == "export":
            self.export_final_video()
        elif hid == "clear":
            self.clear_current_frame()
        elif hid == "reset":
            self.reset_all_states()

    def _cycle_stride(self):
        self.propagation_stride = self.propagation_stride % 4 + 1
        if self.propagation_stride == 1:
            print("Stride 1: SAM2 on EVERY frame (best quality, slowest).")
        else:
            print(f"Stride {self.propagation_stride}: SAM2 on every "
                  f"{self.propagation_stride}th frame + optical flow between.")

    def _cycle_preview(self):
        self.matte_preview_mode = (self.matte_preview_mode + 1) % 3
        if self.matte_preview_mode > 0 and not np.any(self.sam_mask_cache[self.current_frame]):
            self.flash("No mask on this frame - track or paint first.")
            self.matte_preview_mode = 0
            return
        names = {0: "off", 1: "green-screen comp", 2: "raw alpha"}
        self.flash(f"Matte preview: {names[self.matte_preview_mode]}")

    def _cycle_export_format(self):
        order = ("mp4", "prores4444", "png_seq")
        self.export_format = order[(order.index(self.export_format) + 1)
                                   % len(order)]
        if self.export_format == "prores4444" and shutil.which("ffmpeg") is None:
            self.flash("ProRes 4444 needs ffmpeg (brew install ffmpeg) - "
                       "export will fall back to MP4 until it is installed.", 6.0)
            return
        names = {"mp4": "8-bit MP4 (universal, lossy)",
                 "prores4444": "ProRes 4444 .mov (10-bit, RGB + alpha)",
                 "png_seq": "16-bit PNG sequence (lossless)"}
        self.flash("Matte format: " + names[self.export_format])

    def _cycle_export_outputs(self):
        order = ("both", "matte", "green")
        self.export_outputs = order[(order.index(self.export_outputs) + 1)
                                    % len(order)]
        names = {"both": "matte + green-screen comp",
                 "matte": "matte only",
                 "green": "green-screen comp only"}
        self.flash("Export outputs: " + names[self.export_outputs])

    def handle_mouse(self, event, x, y, flags, param):
        if not self.model_loaded:
            return

        # Ignore ALL mouse input while a long GPU op is running. Otherwise the
        # cv2.waitKey(1) inside draw_and_show_progress() can fire this callback
        # re-entrantly mid-propagation and call resync_sam2_state() -> reset_state(),
        # which wipes SAM2's conditioning frames and crashes propagate_in_video
        # with "assert len(cond_frame_outputs) > 0".
        if self.is_tracking:
            return

        # Welcome screen: only the IMPORT button is live (processed on the main
        # thread via the trigger flag).
        if not self.video_loaded:
            if event == cv2.EVENT_LBUTTONDOWN and self._hit_test("import", x, y):
                self.trigger_import_dialog = True
            return

        over_video = x < VIDEO_W and y < VIDEO_H
        if over_video:
            self.mouse_pos = (x, y)
            self.mouse_over_video = True
        else:
            self.mouse_pos = (min(x, VIDEO_W - 1), min(y, VIDEO_H - 1))
            self.mouse_over_video = False

        if event == cv2.EVENT_LBUTTONDOWN:
            self.mouse_pressed = True
            # Matte Finesse sliders grab first (they sit inside button territory)
            for sid, *_ in self.SLIDERS:
                if self._hit_test(f"slider:{sid}", x, y):
                    self.active_slider = sid
                    self._slider_from_x(sid, x)
                    return
            if self._hit_test("timeline", x, y):
                self._timeline_drag = True
                self._scrub_to(x)
                return
            hid = self._which_hit(x, y)
            if hid is not None:
                self._on_button(hid)
                return
            if over_video:
                if self.tool_mode == "auto":
                    self.add_click_refinement(x, y, is_positive=True)
                elif self.tool_mode == "brush":
                    self.brush_type = "add"
                    self.last_brush_pos = (x, y)
                    self.draw_brush(x, y, is_erase=False)
                    self._paint_tick()

        elif event == cv2.EVENT_RBUTTONDOWN:
            self.mouse_pressed = True
            if over_video:
                if self.tool_mode == "auto":
                    self.add_click_refinement(x, y, is_positive=False)
                elif self.tool_mode == "brush":
                    self.brush_type = "erase"
                    self.last_brush_pos = (x, y)
                    self.draw_brush(x, y, is_erase=True)
                    self._paint_tick()

        elif event == cv2.EVENT_LBUTTONUP or event == cv2.EVENT_RBUTTONUP:
            was_brushing = (self.mouse_pressed and self.tool_mode == "brush"
                            and self.last_brush_pos is not None)
            self.mouse_pressed = False
            self.last_brush_pos = None
            self.active_slider = None
            self._timeline_drag = False
            if was_brushing:
                self.resync_sam2_state()

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.active_slider is not None and self.mouse_pressed:
                self._slider_from_x(self.active_slider, x)
            elif self._timeline_drag and self.mouse_pressed:
                self._scrub_to(x)
            elif (self.mouse_pressed and over_video and self.tool_mode == "brush"
                  and self.last_brush_pos is not None):
                self.draw_brush(x, y, is_erase=(self.brush_type == "erase"),
                                last_pos=self.last_brush_pos)
                self.last_brush_pos = (x, y)
                self._paint_tick()

        elif event == cv2.EVENT_MOUSEWHEEL:
            if self.tool_mode == "brush":
                # Convert unsigned 32-bit to signed 32-bit to fix macOS scroll direction
                signed_flags = flags - 0x100000000 if (flags & 0x80000000) else flags
                if signed_flags > 0:
                    self.brush_radius = min(100, self.brush_radius + 2)
                elif signed_flags < 0:
                    self.brush_radius = max(1, self.brush_radius - 2)
                self._paint_tick()

def main():
    # Automatically switch macOS input method to English (ABC/US) to prevent waitKey Cocoa crashes/no-trigger bugs
    try:
        import subprocess
        import sys
        if sys.platform == "darwin":
            switcher_path = os.path.join(os.path.dirname(__file__), "select_english_input")
            if os.path.exists(switcher_path):
                subprocess.run([switcher_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                print("macOS input method automatically switched to English to prevent crashes.")
    except Exception as e:
        print(f"Note: Failed to auto-switch input method: {e}")

    # Run all GPU inference in half precision for speed. Entered once for the whole
    # process (the pattern used by SAM2's own demos). Toggle via USE_HALF_PRECISION.
    if USE_HALF_PRECISION and DEVICE.type in ("mps", "cuda"):
        torch.autocast(device_type=DEVICE.type, dtype=HALF_DTYPE).__enter__()
        print(f"Half-precision inference enabled ({HALF_DTYPE}, device={DEVICE.type}).")

    gui = MagicMaskGUI()
    
    cv2.namedWindow("Magic Mask Studio", cv2.WINDOW_NORMAL)
    # Canvas is 1280x720 (960x540 viewport + right rail + bottom deck). Keep the
    # 16:9 ratio when resizing so the UI isn't stretched non-uniformly.
    cv2.resizeWindow("Magic Mask Studio", 1440, 810)
    
    def mouse_event(event, x, y, flags, param):
        gui.handle_mouse(event, x, y, flags, param)
        
    cv2.setMouseCallback("Magic Mask Studio", mouse_event)
    
    # Render loop start
    while True:
        # Check if welcome button was clicked and trigger AppleScript safely on main thread
        if gui.trigger_import_dialog:
            gui.trigger_import_dialog = False
            gui.import_video_dialog()
            continue
            
        # 1. Safe loading check
        if not gui.model_loaded:
            # Paint loading screen once
            display_img = gui.render_frame()
            cv2.imshow("Magic Mask Studio", display_img)
            cv2.waitKey(1)
            # Load (Updates progress bar inside window)
            gui.load_models_safely()
            continue
            
        # 2. Main video playing update
        if gui.video_loaded and gui.is_playing:
            gui.current_frame = (gui.current_frame + 1) % gui.total_frames
            
        # 3. Main draw
        display_img = gui.render_frame()
        cv2.imshow("Magic Mask Studio", display_img)
        
        delay = int(1000.0 / gui.fps) if (gui.video_loaded and gui.is_playing) else 15
        key = cv2.waitKey(delay) & 0xFF
        
        # Escape key to exit
        if key == 27:
            break
            
        if gui.video_loaded:
            # Mode triggers (Tab: auto -> brush -> auto; from no tool -> auto)
            if key == ord('\t'):
                gui.tool_mode = "brush" if gui.tool_mode == "auto" else "auto"
                print(f"Tool mode toggled to: {gui.tool_mode}")
            elif key == ord('c') or key == ord('C'):
                gui.clear_current_frame()
            elif key == ord('r') or key == ord('R'):
                gui.reset_all_states()

            # Play/Pause trigger
            elif key == ord('p') or key == ord('P'):
                gui.is_playing = not gui.is_playing
                print(f"Playback toggled: {'PLAY' if gui.is_playing else 'PAUSE'}")

            # Matte preview cycle: off -> green comp -> raw alpha -> off
            elif key == ord('m') or key == ord('M'):
                gui._cycle_preview()

            # Loupe zoom cycle, any mode: 1 (off) -> 2 -> 3 -> 5 -> 1
            elif key == ord('z') or key == ord('Z'):
                gui.loupe_zoom = {1: 2, 2: 3, 3: 5, 5: 1}.get(gui.loupe_zoom, 2)
                print("Loupe zoom: " + ("off" if gui.loupe_zoom == 1 else f"{gui.loupe_zoom}x"))

            # Keyframe stride for tracking (S cycles 1 -> 2 -> 3 -> 4 -> 1)
            elif key == ord('s') or key == ord('S'):
                gui._cycle_stride()

            # IN / OUT range points (always i / o, no overlap with brush keys)
            elif key == ord('i') or key == ord('I'):
                gui.start_frame = gui.current_frame
                print(f"IN point set to frame {gui.start_frame}")
            elif key == ord('o') or key == ord('O'):
                gui.end_frame = gui.current_frame
                print(f"OUT point set to frame {gui.end_frame}")

            # Brush size (always [ / ] and - / +)
            elif key == ord('[') or key == ord('-') or key == ord('_'):
                gui.brush_radius = max(1, gui.brush_radius - 2)
                print(f"Brush radius: {gui.brush_radius}")
            elif key == ord(']') or key == ord('+') or key == ord('='):
                gui.brush_radius = min(100, gui.brush_radius + 2)
                print(f"Brush radius: {gui.brush_radius}")

            # Step one frame at a time (, / .) -- pauses playback while scrubbing
            elif key == ord(',') or key == ord('<'):
                gui.is_playing = False
                gui.current_frame = max(0, gui.current_frame - 1)
            elif key == ord('.') or key == ord('>'):
                gui.is_playing = False
                gui.current_frame = min(gui.total_frames - 1, gui.current_frame + 1)

            # Run tracking (Space bar)
            elif key == 32:
                gui.run_propagation()

            # Export (Enter key)
            elif key == 13 or key == 10:
                gui.export_final_video()
                
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
