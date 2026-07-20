"""Magic Mask Studio -- pure-SAM workflow.

One tracking step instead of three. Two toolbar tools, both off by default
(clicks scrub safely until one is activated):

- AUTO: shows the YOLOv8 detection boxes; left-click adds the instance mask
  under the click to the frame's mask, right-click removes it.
- BRUSH: paints/erases anything YOLO misses; Z cycles a cursor-following
  loupe through 1x (off) / 2x / 3x / 5x.

SAM never sees clicks -- at SPACE the composed mask is fed to SAM2 as a mask
prompt, and SAM2 does the tracking and draws every other frame, so the matte is
still all-SAM apart from the seed keyframes you composed. Everything else
(CoreML fp16 encoder, fp16 autocast, S-key stride control) is inherited from v3.

V4.1: the IN/OUT range is now enforced end-to-end -- prompts outside it are
ignored by tracking (starting outside the range produces nothing), and the
exported matte stays FULL-LENGTH (frame-aligned with the source) but is forced
black on every frame outside IN..OUT. The
keyframe-stride tracker now forwards YOLO box prompts to SAM2 too (it used to
drop them, hurting quality at the default stride 2). AUTO and BRUSH are
explicit toolbar buttons (click again to turn off; Tab still toggles between
them); YOLO only runs while AUTO is active, so scrubbing stays fast. Clicks
moved from SAM point-prompting to pure YOLO detection picking: each left-click
merges the clicked detection's instance mask into the frame, right-click
carves it out, on empty and tracked frames alike -- deterministic, instant (no
SAM call per click), and a post-track fix never wipes the frame. The composed
mask is the frame's keyframe for the next SPACE re-track.

Incremental re-track: after the first TRACK, SPACE only re-runs SAM2 from
(earliest new/changed keyframe - 5) to the OUT point -- everything before that
keeps its masks, so a fix near the end no longer re-tracks the whole range.
Deleting a keyframe (C) or changing IN/OUT forces the next TRACK to be full.
Lost-target detection: during propagation the mask area and SAM2's own object
score are monitored; when the target likely got lost, the GUI jumps to the
first suspicious frame -- fix the mask there and SPACE re-tracks just the tail.

Run from the project root:  ./venv/bin/python scripts/sam2_magic_mask.py
"""
import os
import sys
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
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
        self.current_step = 1  # 1: SAM Track & Refine, 2: Export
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
        
        os.makedirs("models", exist_ok=True)
        os.makedirs("masked", exist_ok=True)
        self.download_models()

    def download_models(self):
        if not os.path.exists(SAM2_CHECKPOINT):
            print(f"Downloading SAM 2 weights...")
            url = "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt"
            urllib.request.urlretrieve(url, SAM2_CHECKPOINT)
            
        if not os.path.exists(YOLO_CHECKPOINT):
            print(f"Downloading YOLOv8m-seg weights...")
            url = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m-seg.pt"
            urllib.request.urlretrieve(url, YOLO_CHECKPOINT)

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
        display_img = self.render_frame()
        
        # Only draw the bottom panel progress bar if the video workspace is active!
        if self.video_loaded:
            w = 280
            h = 14
            x_start = 630
            # Row 4 in the 150px panel sits at absolute y = 540 + 110 = 650
            y_start = 540 + 110
            
            # Frame
            cv2.rectangle(display_img, (x_start, y_start), (x_start + w, y_start + h), (100, 100, 100), 1)
            # Fill
            fill_w = int(w * min(1.0, max(0.0, self.progress_pct)))
            if fill_w > 0:
                cv2.rectangle(display_img, (x_start, y_start), (x_start + fill_w, y_start + h), (0, 242, 254), -1)
            # Percentage (right of bar)
            pct_str = f"{int(self.progress_pct * 100)}%"
            cv2.putText(display_img, pct_str, (x_start + w + 10, y_start + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 242, 254), 1)
            # Msg — drawn at left side of Row 4 (x=50) so it never overlaps "Out:" label (x=840)
            if self.progress_msg:
                cv2.putText(display_img, self.progress_msg, (50, 540 + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)
            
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
        self.resync_sam2_state()
        print(f"Cleared all prompts on frame {f}.")

    def _reset_incremental_bookkeeping(self):
        self.dirty_prompt_frames.clear()
        self.tracked_once = False
        self.force_full_track = False
        self.last_track_range = None

    def clear_sam_refinements(self):
        self.brush_masks_dict = {}
        self.refined_frames.clear()
        self._reset_incremental_bookkeeping()

        if self.sam_mask_cache is not None:
            self.sam_mask_cache.fill(False)
        if self.inference_state is not None:
            self.predictor.reset_state(self.inference_state)
        print("Cleared all SAM prompts and masks.")

    def reset_all_states(self):
        self.brush_masks_dict = {}
        self.refined_frames.clear()
        self._reset_incremental_bookkeeping()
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

    def export_final_video(self):
        import queue
        import threading
        
        f_start, f_end = self.start_frame, self.end_frame
        if f_end < f_start:
            self.flash(f"OUT ({f_end}) is before IN ({f_start}) - fix the range first (I/O keys).")
            return

        print(f"Starting 4K Edge-Refinement Exporter (Async); masks confined to frames {f_start}-{f_end}...")
        self.is_tracking = True
        base_name = os.path.splitext(self.video_name)[0]
        os.makedirs("masked", exist_ok=True)
        # Full-length matte, frame-aligned with the source video. The IN/OUT range
        # only bounds WHERE masks may appear -- every frame outside it is black,
        # even if stray masks exist there in the cache.
        output_sam_path = os.path.join("masked", f"sam_masked_{base_name}.mp4")

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print("Error opening original video.")
            self.is_tracking = False
            return
            
        radius = 8
        eps = 1e-4
        feather_size = 5
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_sam = cv2.VideoWriter(output_sam_path, fourcc, self.fps, (self.width, self.height), isColor=False)

        sam_queue = queue.Queue(maxsize=30)

        def sam_writer():
            while True:
                item = sam_queue.get()
                if item is None:
                    break
                out_sam.write(item)
                sam_queue.task_done()

        t_sam = threading.Thread(target=sam_writer)
        t_sam.start()
        
        def refine_mask(frame, low_res_mask, feather_size):
            """Upscale + guided filter + feather a 540p bool mask to full 4K/native res."""
            if not np.any(low_res_mask):
                return np.zeros((self.height, self.width), dtype=np.uint8)
            frame_gpu = torch.from_numpy(frame).to(DEVICE)
            guide_4k_gpu = (0.299 * frame_gpu[:, :, 2].float() +
                            0.587 * frame_gpu[:, :, 1].float() +
                            0.114 * frame_gpu[:, :, 0].float()).unsqueeze(0).unsqueeze(0) / 255.0
            mask_low_gpu = torch.from_numpy(low_res_mask).float().to(DEVICE).unsqueeze(0).unsqueeze(0)
            mask_4k_gpu  = F.interpolate(mask_low_gpu, size=(self.height, self.width), mode='bilinear', align_corners=False)
            refined_gpu  = guided_filter_pytorch(guide_4k_gpu, mask_4k_gpu, radius=radius, eps=eps)
            refined      = np.clip(refined_gpu[0, 0].cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            if feather_size > 0:
                fs = feather_size + 1 if feather_size % 2 == 0 else feather_size
                refined = cv2.GaussianBlur(refined, (fs, fs), 0)
            return refined
        
        try:
            black = np.zeros((self.height, self.width), dtype=np.uint8)
            for idx in range(self.total_frames):
                ret, frame = cap.read()
                if not ret:
                    break

                if f_start <= idx <= f_end:
                    sam_refined = refine_mask(frame, self.sam_mask_cache[idx], feather_size)
                else:
                    sam_refined = black
                sam_queue.put(sam_refined)

                self.progress_pct = (idx + 1) / self.total_frames
                self.progress_msg = f"Exporting 4K: {idx+1}/{self.total_frames}"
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
            # if refine_mask raised mid-way — otherwise the writer blocks forever.
            sam_queue.put(None)
            t_sam.join()
            cap.release()
            out_sam.release()
            self.is_tracking = False

        self.progress_pct = 0.0
        self.progress_msg = ""
        print("\nExporter complete!")
        print(f"Saved SAM mask video (masks only in frames {f_start}-{f_end}, black elsewhere) : {output_sam_path}")

    def draw_button(self, img, text, pt1, pt2, is_active, is_action=False):
        x1, y1 = pt1
        x2, y2 = pt2
        if is_active:
            bg_color = (254, 242, 0) if not is_action else (0, 255, 0)  # Cyan or Green
            text_color = (15, 23, 42)
        else:
            bg_color = (40, 40, 40)
            text_color = (180, 180, 180)
            
        cv2.rectangle(img, pt1, pt2, bg_color, -1)
        cv2.rectangle(img, pt1, pt2, (80, 80, 80), 1)
        
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0]
        text_x = x1 + (x2 - x1 - text_size[0]) // 2
        text_y = y1 + (y2 - y1 + text_size[1]) // 2
        cv2.putText(img, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, text_color, 1)

    # --- Brush magnifier (loupe) ---
    MAG_VIEW = 180  # loupe box size in px (shows MAG_VIEW / loupe_zoom source px)

    def _render_loupe(self, img, ring_color):
        """Build the brush-mode magnifier: a MAG_VIEW x MAG_VIEW patch showing a
        loupe_zoom x nearest-neighbor zoom of the area under the cursor
        (composited with the mask overlay), plus a scaled brush ring and a
        center cross. Z cycles loupe_zoom through 1 (off) / 2 / 3 / 5.
        Must be called BEFORE the 1px cursor ring is drawn on `img` so the zoomed
        view stays clean. Returns (patch, paste_x, paste_y)."""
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
        ring_r = min(self.brush_radius * zoom, view // 2 - 2)
        cv2.circle(patch, center, ring_r, ring_color, 1)
        cv2.drawMarker(patch, center, (255, 255, 255), cv2.MARKER_CROSS, 7, 1)
        cv2.rectangle(patch, (0, 0), (view - 1, view - 1), (200, 200, 200), 1)
        cv2.putText(patch, f"{zoom}x", (view - 30, view - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 242, 254), 1)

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
        # 1. Loading Screen
        if not self.model_loaded:
            img = np.zeros((690, 960, 3), dtype=np.uint8) + 15
            cv2.putText(img, "MAGIC MASK STUDIO - V4 PURE SAM", (240, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(img, "LOADING AI MODELS...", (380, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(img, "Please wait while SAM 2 & YOLO load onto GPU.", (280, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
            
            # Render visual progress bar inside window during startup model loading
            if self.progress_msg:
                w = 280
                h = 14
                x_start = 340
                y_start = 460
                cv2.rectangle(img, (x_start, y_start), (x_start + w, y_start + h), (100, 100, 100), 1)
                fill_w = int(w * min(1.0, max(0.0, self.progress_pct)))
                if fill_w > 0:
                    cv2.rectangle(img, (x_start, y_start), (x_start + fill_w, y_start + h), (0, 242, 254), -1)
                cv2.putText(img, self.progress_msg, (x_start, y_start - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)
                pct_str = f"{int(self.progress_pct * 100)}%"
                cv2.putText(img, pct_str, (x_start + w + 10, y_start + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 242, 254), 1)
                
            return img
            
        # 2. Welcome/Import Screen
        if not self.video_loaded:
            img = np.zeros((690, 960, 3), dtype=np.uint8) + 15
            cv2.putText(img, "MAGIC MASK STUDIO - V4 PURE SAM", (240, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            # Big Welcome Button: x: 300 to 660, y: 280 to 340
            cv2.rectangle(img, (300, 280), (660, 340), (40, 40, 40), -1)
            cv2.rectangle(img, (300, 280), (660, 340), (0, 255, 0), 2)  # Glowing green outline
            cv2.putText(img, "IMPORT VIDEO FILE", (410, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            cv2.putText(img, "Click the button above to import your video", (320, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
            cv2.putText(img, "Supported formats: MP4, MOV, AVI", (360, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
            
            # Overlay extraction progress if active (centered inside window)
            if self.progress_msg:
                w = 280
                h = 14
                x_start = 340
                y_start = 460
                
                # Frame
                cv2.rectangle(img, (x_start, y_start), (x_start + w, y_start + h), (100, 100, 100), 1)
                # Fill
                fill_w = int(w * min(1.0, max(0.0, self.progress_pct)))
                if fill_w > 0:
                    cv2.rectangle(img, (x_start, y_start), (x_start + fill_w, y_start + h), (0, 242, 254), -1)
                # Msg
                cv2.putText(img, self.progress_msg, (x_start, y_start - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)
                pct_str = f"{int(self.progress_pct * 100)}%"
                cv2.putText(img, pct_str, (x_start + w + 10, y_start + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 242, 254), 1)
                
            return img

        # 3. Main Workspace
        frame_idx = self.current_frame
        frame_path = os.path.join(self.temp_frames_dir, f"{frame_idx:05d}.jpg")
        img = cv2.imread(frame_path)
        
        # Render overlays: SAM/Brush user additions are shown as Magenta.
        sam_mask = self.sam_mask_cache[frame_idx]
        
        overlay = img.copy()
        
        # Layer 2: SAM user additions (Magenta) - only when present
        if frame_idx in self.refined_frames and np.any(sam_mask):
            overlay[sam_mask] = [255, 0, 255]  # Magenta
            cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)
            
        # Faint YOLO detection boxes, only while the AUTO tool is active: they
        # mark the click-selectable objects (click inside a box -> that instance
        # mask is added). Keeping them AUTO-only also keeps scrubbing fast --
        # YOLO runs per displayed frame only in this mode.
        if self.current_step == 1 and self.tool_mode == "auto":
            self.run_yolo_detection_on_frame(frame_idx)
            for det in self.yolo_masks_cache.get(frame_idx, []):
                x1, y1, x2, y2 = map(int, det["box"])
                cv2.rectangle(img, (x1, y1), (x2, y2), (110, 110, 110), 1)
                cv2.putText(img, det["class_name"], (x1 + 5, y1 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)

        if self.current_step == 1 and self.tool_mode == "auto":
            # Transient ring where the last click-select landed (fades ~1.2 s)
            if self.last_patch_click is not None:
                px, py, plabel, pt_time = self.last_patch_click
                if time.time() - pt_time < 1.2:
                    color = (255, 128, 0) if plabel == 1 else (0, 0, 255)
                    cv2.circle(img, (int(px), int(py)), 7, color, 2)
                    cv2.circle(img, (int(px), int(py)), 9, (255, 255, 255), 1)

        # Draw Brush outline cursor if hovering in Brush mode
        if self.current_step == 1 and self.tool_mode == "brush":
            cursor_color = (255, 255, 255)
            if self.mouse_pressed:
                if self.brush_type == "add":
                    cursor_color = (0, 255, 0)      # Green for painting
                else:
                    cursor_color = (0, 0, 255)      # Red for erasing
            # Loupe source is grabbed BEFORE the cursor ring is drawn (see
            # _render_loupe); the patch is pasted after so it sits on top.
            loupe = None
            if self.loupe_zoom > 1 and self.mouse_over_video:
                loupe = self._render_loupe(img, cursor_color)
            cv2.circle(img, self.mouse_pos, self.brush_radius, cursor_color, 1)
            if loupe is not None:
                patch, lx, ly = loupe
                img[ly:ly + patch.shape[0], lx:lx + patch.shape[1]] = patch

        # Transient notices (e.g. "prompt outside IN/OUT range") over the video area
        if self.flash_msg and time.time() < self.flash_until:
            (tw, th), _ = cv2.getTextSize(self.flash_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(img, (8, 8), (min(952, 8 + tw + 12), 8 + th + 14), (0, 0, 0), -1)
            cv2.putText(img, self.flash_msg, (14, 8 + th + 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 215, 255), 1)


        # Create bottom info panel (960 x 150 px)
        info_panel = np.zeros((150, 960, 3), dtype=np.uint8) + 20
        
        # Render Interactive Buttons (Row 1)
        self.draw_button(info_panel, "[1] SAM TRACK", (20, 10), (130, 45), self.current_step == 1)
        self.draw_button(info_panel, "[2] EXPORT", (140, 10), (250, 45), self.current_step == 2)

        # Tool buttons: AUTO (YOLO click-select) / BRUSH. Click again to turn off.
        self.draw_button(info_panel, "AUTO", (258, 10), (316, 45), self.tool_mode == "auto")
        brush_txt = "BRUSH" if self.loupe_zoom == 1 else f"BRUSH {self.loupe_zoom}x"
        self.draw_button(info_panel, brush_txt, (324, 10), (382, 45), self.tool_mode == "brush")

        self.draw_button(info_panel, f"[ IN: {self.start_frame} ]", (390, 10), (480, 45), False)
        self.draw_button(info_panel, f"[ OUT: {self.end_frame} ]", (490, 10), (580, 45), False)
        
        play_txt = "PAUSE ||" if not self.is_playing else "PLAY >"
        self.draw_button(info_panel, play_txt, (595, 10), (675, 45), self.is_playing)
        
        # Action button based on Step
        if self.current_step == 1:
            self.draw_button(info_panel, "RUN SAM TRACK", (690, 10), (810, 45), True, is_action=True)
        else:
            self.draw_button(info_panel, "DIRECT EXPORT", (690, 10), (810, 45), True, is_action=True)
            
        # Refinement clear vs baseline reset
        self.draw_button(info_panel, "CLEAR SAM", (825, 10), (885, 45), False)
        self.draw_button(info_panel, "RESET ALL", (895, 10), (950, 45), False)
        
        # Render Mini-Timeline Bar (Row 2)
        timeline_y = 65
        timeline_h = 12
        tl_x_start = 50
        tl_w = 860
        
        # Draw base timeline bar. Every mark uses the SAME proportional frame->x
        # mapping as the cursor and the IN/OUT markers below, so they always stay
        # in sync. (Previously col_w was clamped to a 1px minimum, so on videos with
        # more frames than the bar is wide the marks ran off to the right and the
        # whole timeline looked shifted relative to the cursor.)
        if self.total_frames > 1:
            denom = self.total_frames - 1

            def frame_to_x(f):
                return tl_x_start + int(round(f / denom * tl_w))

            # Per-frame state (vectorized; avoids O(N) np.any calls per render)
            has_sam  = np.array([f in self.refined_frames for f in range(self.total_frames)]) & \
                       np.any(self.sam_mask_cache.reshape(self.total_frames, -1), axis=1)

            # Empty base bar
            cv2.rectangle(info_panel, (tl_x_start, timeline_y),
                          (tl_x_start + tl_w, timeline_y + timeline_h), (50, 50, 50), -1)

            # Highlight the active [IN, OUT] range so the selection is obvious
            cv2.rectangle(info_panel, (frame_to_x(self.start_frame), timeline_y),
                          (frame_to_x(self.end_frame), timeline_y + timeline_h), (85, 85, 85), -1)

            # Paint mask coverage: SAM (magenta).
            # Out-of-range frames are dimmed.
            def paint(frame_indices, base_color):
                for f in frame_indices:
                    f = int(f)
                    in_range = self.start_frame <= f <= self.end_frame
                    color = base_color if in_range else tuple(int(c * 0.4) for c in base_color)
                    x1 = frame_to_x(f)
                    x2 = max(x1 + 1, frame_to_x(f + 1))
                    cv2.rectangle(info_panel, (x1, timeline_y), (x2, timeline_y + timeline_h), color, -1)

            paint(np.nonzero(has_sam)[0],  (255, 0, 255))   # Magenta: SAM additions

            # Draw current frame cursor (Red, taller)
            curr_x = frame_to_x(self.current_frame)
            cv2.rectangle(info_panel, (curr_x - 2, timeline_y - 4), (curr_x + 2, timeline_y + timeline_h + 4), (0, 0, 255), -1)
            
        # Draw timeline labels (Row 3)
        cv2.putText(info_panel, f"In: {self.start_frame}", (tl_x_start, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (254, 242, 0), 1)
        cv2.putText(info_panel, f"Frame: {frame_idx}/{self.total_frames - 1}", (tl_x_start + tl_w // 2 - 50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1)
        stride_txt = f"Stride: {self.propagation_stride}" + ("" if self.propagation_stride > 1 else " (full)")
        cv2.putText(info_panel, stride_txt, (tl_x_start + tl_w // 2 + 120, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 242, 254), 1)
        cv2.putText(info_panel, f"Out: {self.end_frame}", (tl_x_start + tl_w - 70, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (254, 242, 0), 1)
        
        # Draw context-aware help hotkey text (Row 4)
        if self.current_step == 1:
            if self.tool_mode == "brush":
                help_txt = ("TRACK [BRUSH]: L-drag paint | R-drag erase | wheel/[ ] size | "
                            "Z zoom 1/2/3/5x | Tab tool | SPACE track | S stride | C clear")
            elif self.tool_mode == "auto":
                help_txt = ("TRACK [AUTO]: L-click add YOLO-detected object / R-click remove | "
                            "brush for the rest | Tab tool | SPACE track | S stride | C clear")
            else:
                help_txt = ("TRACK: pick a tool - AUTO (click YOLO-detected objects) or BRUSH (paint) | "
                            "Tab tool | SPACE track | S stride | C clear | R reset")
        else:
            help_txt = "EXPORT: ENTER export 4K mask | I/O In/Out | ,/. frame | 1/2 steps | ESC exit"
        cv2.putText(info_panel, help_txt, (tl_x_start, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)
        
        combined = np.vstack((img, info_panel))
        return combined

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

        # Non-blocking WELCOME CLICK handler (Sets trigger flag to be processed in main thread)
        if not self.video_loaded:
            if event == cv2.EVENT_LBUTTONDOWN:
                if 300 <= x <= 660 and 280 <= y <= 340:
                    self.trigger_import_dialog = True
            return
            
        if y < 540:
            self.mouse_pos = (x, y)
            self.mouse_over_video = True
        else:
            self.mouse_pos = (x, 539)
            self.mouse_over_video = False
            
        # Left button down
        if event == cv2.EVENT_LBUTTONDOWN:
            self.mouse_pressed = True
            
            # 1. Click on Button Row (y: 550 to 585)
            if 550 <= y <= 585:
                if 20 <= x <= 130:
                    self.current_step = 1
                    print("Switched to Step 1: SAM Track & Refine.")
                elif 140 <= x <= 250:
                    self.current_step = 2
                    print("Switched to Step 2: Export Video.")
                elif 258 <= x <= 316:
                    self.tool_mode = "auto" if self.tool_mode != "auto" else None
                    print(f"Tool: {self.tool_mode or 'none'}")
                elif 324 <= x <= 382:
                    self.tool_mode = "brush" if self.tool_mode != "brush" else None
                    print(f"Tool: {self.tool_mode or 'none'}")
                elif 390 <= x <= 480:
                    self.start_frame = self.current_frame
                    print(f"Start Frame set to: {self.start_frame}")
                elif 490 <= x <= 580:
                    self.end_frame = self.current_frame
                    print(f"End Frame set to: {self.end_frame}")
                elif 595 <= x <= 675:
                    self.is_playing = not self.is_playing
                    print(f"Playback toggled: {self.is_playing}")
                elif 690 <= x <= 810:
                    if self.current_step == 1:
                        self.run_propagation()
                    else:
                        self.export_final_video()
                elif 825 <= x <= 885:
                    self.clear_sam_refinements()
                elif 895 <= x <= 950:
                    self.reset_all_states()
                    
            # 2. Click on Timeline Bar (y: 603 to 620, absolute = panel timeline_y 65 + 540)
            elif 603 <= y <= 620:
                tl_x_start = 50
                tl_w = 860
                if tl_x_start <= x <= tl_x_start + tl_w:
                    pct = (x - tl_x_start) / float(tl_w)
                    self.current_frame = int(pct * (self.total_frames - 1))
                    self.current_frame = max(0, min(self.total_frames - 1, self.current_frame))
            
            # 3. Click on main image area (no active tool -> click does nothing)
            elif y < 540:
                if self.current_step == 1:
                    if self.tool_mode == "auto":
                        self.add_click_refinement(x, y, is_positive=True)
                    elif self.tool_mode == "brush":
                        self.brush_type = "add"
                        self.last_brush_pos = (x, y)
                        self.draw_brush(x, y, is_erase=False)
                        # Force immediate redraw on macOS
                        display_img = self.render_frame()
                        cv2.imshow("Magic Mask Studio", display_img)
                        cv2.waitKey(1)
                        
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.mouse_pressed = True
            if y < 540 and self.current_step == 1:
                if self.tool_mode == "auto":
                    self.add_click_refinement(x, y, is_positive=False)
                elif self.tool_mode == "brush":
                    self.brush_type = "erase"
                    self.last_brush_pos = (x, y)
                    self.draw_brush(x, y, is_erase=True)
                    # Force immediate redraw on macOS
                    display_img = self.render_frame()
                    cv2.imshow("Magic Mask Studio", display_img)
                    cv2.waitKey(1)
                        
        elif event == cv2.EVENT_LBUTTONUP or event == cv2.EVENT_RBUTTONUP:
            self.mouse_pressed = False
            self.last_brush_pos = None
            if self.current_step == 1 and self.tool_mode == "brush":
                self.resync_sam2_state()
                
        elif event == cv2.EVENT_MOUSEMOVE:
            # Dragging on Timeline Bar — same Y range as click: 603 to 620
            if self.mouse_pressed and (603 <= y <= 620):
                tl_x_start = 50
                tl_w = 860
                if tl_x_start <= x <= tl_x_start + tl_w:
                    pct = (x - tl_x_start) / float(tl_w)
                    self.current_frame = int(pct * (self.total_frames - 1))
                    self.current_frame = max(0, min(self.total_frames - 1, self.current_frame))
            # Dragging brush on image
            elif self.mouse_pressed and y < 540 and self.current_step == 1 and self.tool_mode == "brush":
                self.draw_brush(x, y, is_erase=(self.brush_type == "erase"), last_pos=self.last_brush_pos)
                self.last_brush_pos = (x, y)
                # Force immediate redraw on macOS during drag!
                display_img = self.render_frame()
                cv2.imshow("Magic Mask Studio", display_img)
                cv2.waitKey(1)
                
        elif event == cv2.EVENT_MOUSEWHEEL:
            if self.current_step == 1 and self.tool_mode == "brush":
                # Convert unsigned 32-bit to signed 32-bit to fix macOS scroll direction
                signed_flags = flags - 0x100000000 if (flags & 0x80000000) else flags
                if signed_flags > 0:
                    self.brush_radius = min(100, self.brush_radius + 2)
                elif signed_flags < 0:
                    self.brush_radius = max(1, self.brush_radius - 2)
                # Force immediate redraw on macOS
                display_img = self.render_frame()
                cv2.imshow("Magic Mask Studio", display_img)
                cv2.waitKey(1)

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
    # Canvas is 960x690 (540px video + 150px panel). Keep the same 960:690 aspect
    # ratio (1280x920) so the UI isn't stretched non-uniformly.
    cv2.resizeWindow("Magic Mask Studio", 1280, 920)
    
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
            # Navigation
            if key == ord('1'):
                gui.current_step = 1
                print("Switched to Step 1: SAM Track & Refine.")
            elif key == ord('2'):
                gui.current_step = 2
                print("Switched to Step 2: Export Video.")

            # Mode triggers (Tab: auto -> brush -> auto; from no tool -> auto)
            elif key == ord('\t'):
                if gui.current_step == 1:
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

            # Brush-mode loupe zoom cycle: 1 (off) -> 2 -> 3 -> 5 -> 1
            elif key == ord('z') or key == ord('Z'):
                if gui.tool_mode == "brush":
                    gui.loupe_zoom = {1: 2, 2: 3, 3: 5, 5: 1}.get(gui.loupe_zoom, 2)
                    print("Loupe zoom: " + ("off" if gui.loupe_zoom == 1 else f"{gui.loupe_zoom}x"))

            # Keyframe stride for tracking (S cycles 1 -> 2 -> 3 -> 4 -> 1)
            elif key == ord('s') or key == ord('S'):
                gui.propagation_stride = gui.propagation_stride % 4 + 1
                if gui.propagation_stride == 1:
                    print("Stride 1: SAM2 on EVERY frame (best quality, slowest).")
                else:
                    print(f"Stride {gui.propagation_stride}: SAM2 on every "
                          f"{gui.propagation_stride}th frame + optical flow between "
                          f"(~{gui.propagation_stride}x faster SAM2 part).")
                
            # IN / OUT range points (always i / o, no overlap with brush keys)
            elif key == ord('i') or key == ord('I'):
                gui.start_frame = gui.current_frame
                print(f"IN point set to frame {gui.start_frame}")
            elif key == ord('o') or key == ord('O'):
                gui.end_frame = gui.current_frame
                print(f"OUT point set to frame {gui.end_frame}")

            # Brush size (always [ / ] and - / +; only has an effect in Step 2 brush mode)
            elif key == ord('[') or key == ord('-') or key == ord('_'):
                gui.brush_radius = max(1, gui.brush_radius - 2)
                print(f"Brush radius: {gui.brush_radius}")
            elif key == ord(']') or key == ord('+') or key == ord('='):
                gui.brush_radius = min(100, gui.brush_radius + 2)
                print(f"Brush radius: {gui.brush_radius}")

            # Step one frame at a time (, / .) — pauses playback while scrubbing
            elif key == ord(',') or key == ord('<'):
                gui.is_playing = False
                gui.current_frame = max(0, gui.current_frame - 1)
            elif key == ord('.') or key == ord('>'):
                gui.is_playing = False
                gui.current_frame = min(gui.total_frames - 1, gui.current_frame + 1)

            # Run tracking (Space bar)
            elif key == 32:
                if gui.current_step == 1:
                    gui.run_propagation()
                    
            # Export (Enter key)
            elif key == 13 or key == 10:
                if gui.current_step == 2:
                    gui.export_final_video()
                
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
