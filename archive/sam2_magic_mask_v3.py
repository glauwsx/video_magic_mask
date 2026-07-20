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
        self.current_step = 1  # 1: YOLO Select, 2: Refine & Track, 3: Export
        self.tool_mode = "brush"  # Default to brush, can toggle with Tab if needed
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
        
        # Model variables
        self.predictor = None
        self.yolo_model = None
        self.inference_state = None
        self.width = 0
        self.height = 0
        self.fps = 24.0
        self.total_frames = 0
        self.temp_frames_dir = None
        
        # Selected target track IDs from YOLO
        self.selected_track_ids = set()
        
        # Separate mask caches
        self.yolo_mask_cache = None
        self.sam_mask_cache = None
        self.refined_frames = set()
        
        # Refinement points and brush masks
        self.points_dict = {}
        self.labels_dict = {}
        self.brush_masks_dict = {}
        self.yolo_masks_cache = {}
        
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
        self.yolo_mask_cache = np.zeros((self.total_frames, 540, 960), dtype=bool)
        self.sam_mask_cache = np.zeros((self.total_frames, 540, 960), dtype=bool)
        self.refined_frames.clear()
        
        self.selected_track_ids.clear()
        self.yolo_masks_cache.clear()
        self.points_dict.clear()
        self.labels_dict.clear()
        self.brush_masks_dict.clear()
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

    def select_yolo_track(self, x, y):
        frame_idx = self.current_frame
        # Clamp to the 960x540 mask grid so an edge click never IndexErrors
        x = max(0, min(959, int(x)))
        y = max(0, min(539, int(y)))
        self.run_yolo_detection_on_frame(frame_idx)
        detections = self.yolo_masks_cache.get(frame_idx, [])
        
        hit_det = None
        for det in detections:
            if det["mask"][y, x]:
                hit_det = det
                break
                
        if hit_det is not None:
            t_id = hit_det["track_id"]
            if t_id in self.selected_track_ids:
                self.selected_track_ids.remove(t_id)
                print(f"Deselected object ID {t_id} ('{hit_det['class_name']}')")
            else:
                self.selected_track_ids.add(t_id)
                print(f"Selected object ID {t_id} ('{hit_det['class_name']}')")
                
            print(f"Currently selected IDs for tracking: {list(self.selected_track_ids)}")
            self.update_current_frame_mask()
        else:
            print("Click did not hit any object.")

    def update_current_frame_mask(self):
        f = self.current_frame
        detections = self.yolo_masks_cache.get(f, [])
        combined = np.zeros((540, 960), dtype=bool)
        
        for det in detections:
            if det["track_id"] in self.selected_track_ids:
                combined = combined | det["mask"]
                
        self.yolo_mask_cache[f] = combined

    def generate_yolo_baseline_tracking(self):
        if not self.selected_track_ids:
            print("Please select at least one object in Step 1 first!")
            return
            
        # Guard: if the current frame has no YOLO mask yet, the user hasn't clicked an object.
        if not np.any(self.yolo_mask_cache[self.current_frame]):
            print("No object selected on current frame. Click an object in Step 1 first, then run YOLO+Flow.")
            return
            
        f_start = self.start_frame
        f_end = self.end_frame
        self.is_tracking = True  # block re-entrant mouse callbacks during the animated pass

        # Save the anchor mask and frame BEFORE clearing — reading after clear gives zeros.
        # Also clamp orig_current_frame to [f_start, f_end] so forward/backward passes
        # never write data outside the IN/OUT range (which causes cyan to bleed beyond OUT).
        orig_current_frame = max(f_start, min(f_end, self.current_frame))
        curr_mask_smooth = (self.yolo_mask_cache[self.current_frame].astype(np.float32) * 255.0).astype(np.uint8)
        
        print(f"\n[YOLO+Flow Baseline] Tracking range [{f_start} -> {f_end}], anchor frame: {orig_current_frame}...")
        
        # Clear main mask caches in this range
        self.yolo_mask_cache[f_start : f_end + 1] = False
        self.sam_mask_cache[f_start : f_end + 1] = False
        
        # Restore the anchor frame so forward/backward passes have a valid starting mask
        self.yolo_mask_cache[orig_current_frame] = curr_mask_smooth > 127
        
        # Pre-cache gray frames for Optical Flow (960x540 original)
        gray_frames = {}
        for f in range(f_start, f_end + 1):
            frame_path = os.path.join(self.temp_frames_dir, f"{f:05d}.jpg")
            img = cv2.imread(frame_path)
            gray_frames[f] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Detect only the class(es) the user actually selected in Step 1, so the
        # baseline respects the picked objects (e.g. a dog) instead of always
        # masking person/bag/suitcase. Note: this is class-level, not instance-level
        # (all objects of a selected class in range get masked); use SAM refine in
        # Step 2 for instance-level control.
        anchor_dets = self.yolo_masks_cache.get(self.current_frame, [])
        target_classes = sorted({d["class_id"] for d in anchor_dets
                                 if d["track_id"] in self.selected_track_ids})
        if not target_classes:
            target_classes = [0, 24, 26, 28]  # fallback: person + common bags/suitcase
        print(f"[YOLO+Flow Baseline] Detecting classes: {target_classes}")
        
        total_steps = (f_end - orig_current_frame) + (orig_current_frame - f_start) + 1
        step_counter = 0
        
        # --- 1. FORWARD PASS ---
        prev_mask = curr_mask_smooth.copy()
        prev_gray = gray_frames[orig_current_frame]
        
        for f in range(orig_current_frame + 1, f_end + 1):
            step_counter += 1
            self.progress_pct = min(1.0, step_counter / total_steps)
            self.progress_msg = f"YOLO+Flow Forward: {f}/{f_end}"
            self.current_frame = f  # Animate playback
            self.draw_and_show_progress()
            
            gray = gray_frames[f]
            
            # Predict YOLOv8m-seg on current 960x540 frame
            frame_path = os.path.join(self.temp_frames_dir, f"{f:05d}.jpg")
            img = cv2.imread(frame_path)
            yolo_results = self.yolo_model.predict(
                img, conf=0.15, device=DEVICE, verbose=False, classes=target_classes
            )
            
            # Combine detected target masks
            yolo_mask_f = np.zeros((540, 960), dtype=float)
            if yolo_results[0].masks is not None:
                masks_data = yolo_results[0].masks.data.cpu().numpy()
                for m_data in masks_data:
                    m_540p = cv2.resize(m_data, (960, 540), interpolation=cv2.INTER_NEAREST)
                    yolo_mask_f = np.maximum(yolo_mask_f, m_540p)
                    
            # Calculate Gunnar Farneback Optical Flow on full 960x540 resolution
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            
            # Warp previous frame's mask
            h, w = gray.shape
            flow_map_x, flow_map_y = np.meshgrid(np.arange(w), np.arange(h))
            map_x = (flow_map_x + flow[:, :, 0]).astype(np.float32)
            map_y = (flow_map_y + flow[:, :, 1]).astype(np.float32)
            warped_mask = cv2.remap(prev_mask, map_x, map_y, cv2.INTER_LINEAR)
            
            # Blend: smooth = alpha (0.70) * current_yolo + (1 - alpha) * warped_prev
            blended = 0.70 * (yolo_mask_f * 255.0) + 0.30 * warped_mask
            prev_mask = np.clip(blended, 0, 255).astype(np.uint8)
            prev_gray = gray
            
            # Save output to yolo cache ONLY
            self.yolo_mask_cache[f] = prev_mask > 127
            
        # --- 2. BACKWARD PASS ---
        prev_mask = curr_mask_smooth.copy()
        prev_gray = gray_frames[orig_current_frame]
        
        for f in range(orig_current_frame - 1, f_start - 1, -1):
            step_counter += 1
            self.progress_pct = min(1.0, step_counter / total_steps)
            self.progress_msg = f"YOLO+Flow Backward: {f}/{f_start}"
            self.current_frame = f  # Animate playback
            self.draw_and_show_progress()
            
            gray = gray_frames[f]
            
            # Predict YOLOv8m-seg
            frame_path = os.path.join(self.temp_frames_dir, f"{f:05d}.jpg")
            img = cv2.imread(frame_path)
            yolo_results = self.yolo_model.predict(
                img, conf=0.15, device=DEVICE, verbose=False, classes=target_classes
            )
            
            yolo_mask_f = np.zeros((540, 960), dtype=float)
            if yolo_results[0].masks is not None:
                masks_data = yolo_results[0].masks.data.cpu().numpy()
                for m_data in masks_data:
                    m_540p = cv2.resize(m_data, (960, 540), interpolation=cv2.INTER_NEAREST)
                    yolo_mask_f = np.maximum(yolo_mask_f, m_540p)
                    
            # Calculate Gunnar Farneback Optical Flow on full 960x540 resolution
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            
            # Warp
            h, w = gray.shape
            flow_map_x, flow_map_y = np.meshgrid(np.arange(w), np.arange(h))
            map_x = (flow_map_x + flow[:, :, 0]).astype(np.float32)
            map_y = (flow_map_y + flow[:, :, 1]).astype(np.float32)
            warped_mask = cv2.remap(prev_mask, map_x, map_y, cv2.INTER_LINEAR)
            
            # Blend
            blended = 0.70 * (yolo_mask_f * 255.0) + 0.30 * warped_mask
            prev_mask = np.clip(blended, 0, 255).astype(np.uint8)
            prev_gray = gray
            
            self.yolo_mask_cache[f] = prev_mask > 127
            
        self.progress_pct = 0.0
        self.progress_msg = ""
        self.current_frame = orig_current_frame  # Snap back to user editing frame
        self.is_tracking = False
        print("\n[YOLO+Flow Baseline] Generated successfully.")
        self.resync_sam2_state()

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

    def add_click_refinement(self, x, y, is_positive):
        frame_idx = self.current_frame
        label = 1 if is_positive else 0
        
        if frame_idx not in self.points_dict:
            self.points_dict[frame_idx] = []
            self.labels_dict[frame_idx] = []
            
        self.points_dict[frame_idx].append([x, y])
        self.labels_dict[frame_idx].append(label)
        self.refined_frames.add(frame_idx)
        
        self.resync_sam2_state()

    def draw_brush(self, x, y, is_erase, last_pos=None):
        frame_idx = self.current_frame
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
        
        if frame_idx in self.points_dict:
            del self.points_dict[frame_idx]
            del self.labels_dict[frame_idx]

    def resync_sam2_state(self):
        if self.inference_state is None:
            return
            
        self.predictor.reset_state(self.inference_state)
        
        # 1. Register brush prompts (No snapping on current frame!)
        for f in sorted(self.brush_masks_dict.keys()):
            self.predictor.add_new_mask(self.inference_state, frame_idx=f, obj_id=1, mask=self.brush_masks_dict[f])
                
        # 2. Register click prompts and get outputs
        current_frame_mask = None
        # Only iterate frames that actually have click prompts - don't include empty current frame
        all_click_frames = sorted(self.points_dict.keys())
        
        for f in all_click_frames:
            if f in self.brush_masks_dict:
                continue
                
            if f in self.points_dict:
                pts = np.array(self.points_dict[f], dtype=np.float32)
                lbls = np.array(self.labels_dict[f], dtype=np.int32)
                _, _, mask_logits = self.predictor.add_new_points_or_box(
                    inference_state=self.inference_state,
                    frame_idx=f,
                    obj_id=1,
                    points=pts,
                    labels=lbls
                )
                if f == self.current_frame:
                    current_frame_mask = (mask_logits[0] > 0.0).cpu().numpy().squeeze()
                    
        # Only overwrite/snap the current frame's mask with the SAM prediction if we are in Click mode!
        # In Brush mode, we keep the manual brush mask exactly as the user painted it!
        if self.tool_mode == "click" and current_frame_mask is not None:
            self.sam_mask_cache[self.current_frame] = current_frame_mask
            
        # Force immediate window redraw to show the updated SAM preview in real-time
        if self.video_loaded:
            display_img = self.render_frame()
            cv2.imshow("Magic Mask Studio", display_img)
            cv2.waitKey(1)

    def clear_current_frame(self):
        f = self.current_frame
        if f in self.points_dict: del self.points_dict[f]
        if f in self.labels_dict: del self.labels_dict[f]
        if f in self.brush_masks_dict: del self.brush_masks_dict[f]
        if f in self.refined_frames:
            self.refined_frames.remove(f)
            
        self.sam_mask_cache[f] = False  # Zero out SAM — show YOLO baseline again
        self.resync_sam2_state()
        print(f"Cleared refinements on frame {f}. Reverted to YOLO baseline.")

    def clear_sam_refinements(self):
        self.points_dict = {}
        self.labels_dict = {}
        self.brush_masks_dict = {}
        self.refined_frames.clear()
        
        if self.sam_mask_cache is not None:
            self.sam_mask_cache.fill(False)  # Zero out — show YOLO baseline everywhere again
        if self.inference_state is not None:
            self.predictor.reset_state(self.inference_state)
        print("Cleared all SAM manual refinements. YOLO baseline intact.")

    def reset_all_states(self):
        self.selected_track_ids.clear()
        self.points_dict = {}
        self.labels_dict = {}
        self.brush_masks_dict = {}
        self.refined_frames.clear()
        if self.yolo_mask_cache is not None: self.yolo_mask_cache.fill(False)
        if self.sam_mask_cache is not None: self.sam_mask_cache.fill(False)
        if self.inference_state is not None:
            self.predictor.reset_state(self.inference_state)
        print("Reset complete. All frames cleared.")

    def _propagate_keyframes_with_flow(self, f_start, f_end, manual_prompt_frames):
        """Fast tracking: run SAM2 only on keyframes (every PROPAGATION_STRIDE frames,
        plus the range ends and every prompt frame), then fill the frames in between by
        warping the previous keyframe's mask with Gunnar Farneback optical flow.

        Uses a SEPARATE SAM2 state built on a keyframe-only temp folder, so
        self.inference_state (the full-video state used for interactive editing) is
        left untouched."""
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
            for f in sorted(self.points_dict.keys()):
                if f in self.brush_masks_dict or f not in kf_index:
                    continue
                pts = np.array(self.points_dict[f], dtype=np.float32)
                lbls = np.array(self.labels_dict[f], dtype=np.int32)
                self.predictor.add_new_points_or_box(inference_state=kf_state,
                                                     frame_idx=kf_index[f], obj_id=1,
                                                     points=pts, labels=lbls)

            # 5. Propagate over keyframes (both directions); store masks at ORIGINAL indices.
            start_fwd = kf_index[min(manual_prompt_frames)]
            start_bwd = kf_index[max(manual_prompt_frames)]
            n_kf = len(keyframes)
            done = 0
            for reverse, start_seq in [(False, start_fwd), (True, start_bwd)]:
                for seq_idx, obj_ids, mask_logits in self.predictor.propagate_in_video(
                        kf_state, start_frame_idx=start_seq, reverse=reverse):
                    orig = keyframes[seq_idx]
                    mask = (mask_logits[0] > 0.0).cpu().numpy().squeeze()
                    self.sam_mask_cache[orig] = mask
                    self.refined_frames.add(orig)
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

    def run_propagation(self):
        self.is_tracking = True
        try:
            if self.inference_state is None:
                print("Error: Inference state is not initialized.")
                return
                
            f_start = self.start_frame
            f_end = self.end_frame
            orig_current_frame = self.current_frame
            
            # Find all frames that have manual edits (brush or clicks)
            manual_prompt_frames = sorted(set(self.brush_masks_dict.keys()) | set(self.points_dict.keys()))
            
            if manual_prompt_frames:
                start_forward_frame = min(manual_prompt_frames)
                start_backward_frame = max(manual_prompt_frames)
                print(f"Running propagation with manual prompts at {manual_prompt_frames} over range [{f_start} -> {f_end}]...")
            else:
                print(f"No manual prompts found. Please use brush or click to mark at least one frame before tracking.")
                return

            # Fast path: run SAM2 on keyframes only and fill the gaps with optical flow.
            if self.propagation_stride > 1:
                self._propagate_keyframes_with_flow(f_start, f_end, manual_prompt_frames)
                self.current_frame = orig_current_frame
                self.resync_sam2_state()
                return

            dirs = [(False, "Forward"), (True, "Backward")]
                
            total_steps = max(0, f_end - start_forward_frame) + max(0, start_backward_frame - f_start)
                    
            if total_steps <= 0:
                print(f"Range requires no tracking. total_steps={total_steps}, start_forward={start_forward_frame}, start_backward={start_backward_frame}")
                return
                
            self.resync_sam2_state()
            step_counter = 0
            
            for reverse, dname in dirs:
                start_f = start_backward_frame if reverse else start_forward_frame
                if not reverse and start_f > f_end:
                    continue
                if reverse and start_f < f_start:
                    continue
                    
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
            self.current_frame = orig_current_frame  # Snap back to user editing frame
            self.resync_sam2_state() # Trigger final redraw to show current frame mask correctly
            print("\nPropagation finished successfully.")
            
        except Exception as e:
            import traceback
            print("ERROR IN PROPAGATION:")
            traceback.print_exc()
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
        
        print("Starting 4K Edge-Refinement Exporter (Async)...")
        self.is_tracking = True
        base_name = os.path.splitext(self.video_name)[0]
        output_yolo_path = os.path.join("masked", f"yolo_masked_{base_name}.mp4")
        output_sam_path  = os.path.join("masked", f"sam_masked_{base_name}.mp4")

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print("Error opening original video.")
            self.is_tracking = False
            return
            
        radius = 8
        eps = 1e-4
        feather_size = 5
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_yolo = cv2.VideoWriter(output_yolo_path, fourcc, self.fps, (self.width, self.height), isColor=False)
        out_sam  = cv2.VideoWriter(output_sam_path,  fourcc, self.fps, (self.width, self.height), isColor=False)
        
        yolo_queue = queue.Queue(maxsize=30)
        sam_queue  = queue.Queue(maxsize=30)
        
        def yolo_writer():
            while True:
                item = yolo_queue.get()
                if item is None:
                    break
                out_yolo.write(item)
                yolo_queue.task_done()
                
        def sam_writer():
            while True:
                item = sam_queue.get()
                if item is None:
                    break
                out_sam.write(item)
                sam_queue.task_done()
                
        t_yolo = threading.Thread(target=yolo_writer)
        t_sam  = threading.Thread(target=sam_writer)
        t_yolo.start()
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
            for idx in range(self.total_frames):
                ret, frame = cap.read()
                if not ret:
                    break

                yolo_refined = refine_mask(frame, self.yolo_mask_cache[idx], feather_size)
                sam_refined  = refine_mask(frame, self.sam_mask_cache[idx],  feather_size)

                yolo_queue.put(yolo_refined)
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
            # Always signal the writer threads to stop and release resources, even
            # if refine_mask raised mid-way — otherwise the writers block forever.
            yolo_queue.put(None)
            sam_queue.put(None)
            t_yolo.join()
            t_sam.join()
            cap.release()
            out_yolo.release()
            out_sam.release()
            self.is_tracking = False

        self.progress_pct = 0.0
        self.progress_msg = ""
        print("\nExporter complete!")
        print(f"Saved YOLO baseline mask : {output_yolo_path}")
        print(f"Saved SAM additions mask : {output_sam_path}")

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

    def render_frame(self):
        # 1. Loading Screen
        if not self.model_loaded:
            img = np.zeros((690, 960, 3), dtype=np.uint8) + 15
            cv2.putText(img, "MAGIC MASK STUDIO", (340, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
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
            cv2.putText(img, "MAGIC MASK STUDIO", (340, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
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
        
        # Render overlays: YOLO baseline is always shown as Cyan.
        # SAM/Brush user additions are shown as Magenta layered on top.
        yolo_mask = self.yolo_mask_cache[frame_idx]
        sam_mask = self.sam_mask_cache[frame_idx]
        
        overlay = img.copy()
        
        # Layer 1: YOLO baseline (Cyan) - always visible
        if np.any(yolo_mask):
            overlay[yolo_mask] = [255, 255, 0]  # Cyan
            
        # Layer 2: SAM user additions (Magenta) - only when present, drawn on top
        if frame_idx in self.refined_frames and np.any(sam_mask):
            overlay[sam_mask] = [255, 0, 255]  # Magenta
            
        if np.any(yolo_mask) or (frame_idx in self.refined_frames and np.any(sam_mask)):
            cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)
            
        # Draw YOLO detections overlay in Step 1 (Show bounding boxes)
        if self.current_step == 1:
            self.run_yolo_detection_on_frame(frame_idx)
            detections = self.yolo_masks_cache.get(frame_idx, [])
            for det in detections:
                x1, y1, x2, y2 = map(int, det["box"])
                is_selected = det["track_id"] in self.selected_track_ids
                color = (0, 255, 0) if is_selected else (79, 172, 254)
                thickness = 2 if is_selected else 1
                cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
                cv2.putText(img, f"ID {det['track_id']}: {det['class_name']}", (x1 + 5, y1 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                
        # Draw points in Step 2 Point mode
        if self.current_step == 2 and self.tool_mode == "click" and frame_idx in self.points_dict:
            for pt, lbl in zip(self.points_dict[frame_idx], self.labels_dict[frame_idx]):
                color = (255, 128, 0) if lbl == 1 else (0, 0, 255)
                cv2.circle(img, (int(pt[0]), int(pt[1])), 5, color, -1)
                cv2.circle(img, (int(pt[0]), int(pt[1])), 6, (255, 255, 255), 1)
                
        # Draw Brush outline cursor if hovering in Step 2 Brush mode
        if self.current_step == 2 and self.tool_mode == "brush":
            cursor_color = (255, 255, 255)
            if self.mouse_pressed:
                if self.brush_type == "add":
                    cursor_color = (0, 255, 0)      # Green for painting
                else:
                    cursor_color = (0, 0, 255)      # Red for erasing
            cv2.circle(img, self.mouse_pos, self.brush_radius, cursor_color, 1)
            
        # Create bottom info panel (960 x 150 px)
        info_panel = np.zeros((150, 960, 3), dtype=np.uint8) + 20
        
        # Render Interactive Buttons (Row 1)
        self.draw_button(info_panel, "[1] YOLO SELECT", (20, 10), (130, 45), self.current_step == 1)
        self.draw_button(info_panel, "[2] SAM REFINE", (140, 10), (250, 45), self.current_step == 2)
        self.draw_button(info_panel, "[3] EXPORT", (260, 10), (370, 45), self.current_step == 3)
        
        self.draw_button(info_panel, f"[ IN: {self.start_frame} ]", (390, 10), (480, 45), False)
        self.draw_button(info_panel, f"[ OUT: {self.end_frame} ]", (490, 10), (580, 45), False)
        
        play_txt = "PAUSE ||" if not self.is_playing else "PLAY >"
        self.draw_button(info_panel, play_txt, (595, 10), (675, 45), self.is_playing)
        
        # Action button based on Step
        if self.current_step == 1:
            self.draw_button(info_panel, "RUN YOLO+FLOW", (690, 10), (810, 45), True, is_action=True)
        elif self.current_step == 2:
            self.draw_button(info_panel, "RUN SAM TRACK", (690, 10), (810, 45), True, is_action=True)
        elif self.current_step == 3:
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
            has_yolo = np.any(self.yolo_mask_cache.reshape(self.total_frames, -1), axis=1)
            has_sam  = np.array([f in self.refined_frames for f in range(self.total_frames)]) & \
                       np.any(self.sam_mask_cache.reshape(self.total_frames, -1), axis=1)

            # Empty base bar
            cv2.rectangle(info_panel, (tl_x_start, timeline_y),
                          (tl_x_start + tl_w, timeline_y + timeline_h), (50, 50, 50), -1)

            # Highlight the active [IN, OUT] range so the selection is obvious
            cv2.rectangle(info_panel, (frame_to_x(self.start_frame), timeline_y),
                          (frame_to_x(self.end_frame), timeline_y + timeline_h), (85, 85, 85), -1)

            # Paint mask coverage: YOLO (cyan) first, SAM (magenta) on top.
            # Out-of-range frames are dimmed.
            def paint(frame_indices, base_color):
                for f in frame_indices:
                    f = int(f)
                    in_range = self.start_frame <= f <= self.end_frame
                    color = base_color if in_range else tuple(int(c * 0.4) for c in base_color)
                    x1 = frame_to_x(f)
                    x2 = max(x1 + 1, frame_to_x(f + 1))
                    cv2.rectangle(info_panel, (x1, timeline_y), (x2, timeline_y + timeline_h), color, -1)

            paint(np.nonzero(has_yolo)[0], (254, 242, 0))   # Cyan: YOLO baseline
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
            help_txt = "STEP 1 - SELECT: click objects to pick | G: generate baseline | I/O: In/Out | ,/. frame | 1/2/3 steps | ESC exit"
        elif self.current_step == 2:
            tool_name = "BRUSH" if self.tool_mode == "brush" else "CLICK"
            help_txt = f"STEP 2 - REFINE [{tool_name}]: Tab tool | L/R-click add/erase | [ ] brush size | SPACE track | S stride | C clear | R reset"
        else:
            help_txt = "STEP 3 - EXPORT: ENTER export 4K masks | I/O In/Out | ,/. frame | 1/2/3 steps | ESC exit"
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
        else:
            self.mouse_pos = (x, 539)
            
        # Left button down
        if event == cv2.EVENT_LBUTTONDOWN:
            self.mouse_pressed = True
            
            # 1. Click on Button Row (y: 550 to 585)
            if 550 <= y <= 585:
                if 20 <= x <= 130:
                    self.current_step = 1
                    print("Switched to Step 1: YOLO Select.")
                elif 140 <= x <= 250:
                    self.current_step = 2
                    print("Switched to Step 2: Refine & Track.")
                elif 260 <= x <= 370:
                    self.current_step = 3
                    print("Switched to Step 3: Export Video.")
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
                        self.generate_yolo_baseline_tracking()
                    elif self.current_step == 2:
                        self.run_propagation()
                    elif self.current_step == 3:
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
            
            # 3. Click on main image area
            elif y < 540:
                if self.current_step == 1:
                    self.select_yolo_track(x, y)
                elif self.current_step == 2:
                    if self.tool_mode == "click":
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
            if y < 540 and self.current_step == 2:
                if self.tool_mode == "click":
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
            if self.current_step == 2 and self.tool_mode == "brush":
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
            elif self.mouse_pressed and y < 540 and self.current_step == 2 and self.tool_mode == "brush":
                self.draw_brush(x, y, is_erase=(self.brush_type == "erase"), last_pos=self.last_brush_pos)
                self.last_brush_pos = (x, y)
                # Force immediate redraw on macOS during drag!
                display_img = self.render_frame()
                cv2.imshow("Magic Mask Studio", display_img)
                cv2.waitKey(1)
                
        elif event == cv2.EVENT_MOUSEWHEEL:
            if self.current_step == 2 and self.tool_mode == "brush":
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
                print("Switched to Step 1: YOLO Select.")
            elif key == ord('2'):
                gui.current_step = 2
                print("Switched to Step 2: Refine & Track.")
            elif key == ord('3'):
                gui.current_step = 3
                print("Switched to Step 3: Export Video.")
                
            # Mode triggers
            elif key == ord('\t'):
                if gui.current_step == 2:
                    gui.tool_mode = "brush" if gui.tool_mode == "click" else "click"
                    print(f"Tool mode toggled to: {gui.tool_mode}")
            elif key == ord('c') or key == ord('C'):
                gui.clear_current_frame()
            elif key == ord('r') or key == ord('R'):
                gui.reset_all_states()
                
            # Play/Pause trigger
            elif key == ord('p') or key == ord('P'):
                gui.is_playing = not gui.is_playing
                print(f"Playback toggled: {'PLAY' if gui.is_playing else 'PAUSE'}")

            # Keyframe stride for tracking (S cycles 1 -> 2 -> 3 -> 4 -> 1)
            elif key == ord('s') or key == ord('S'):
                gui.propagation_stride = gui.propagation_stride % 4 + 1
                if gui.propagation_stride == 1:
                    print("Stride 1: SAM2 on EVERY frame (best quality, slowest).")
                else:
                    print(f"Stride {gui.propagation_stride}: SAM2 on every "
                          f"{gui.propagation_stride}th frame + optical flow between "
                          f"(~{gui.propagation_stride}x faster SAM2 part).")
                
            # Global YOLO Baseline Generation Trigger
            elif key == ord('g') or key == ord('G'):
                if gui.current_step == 1:
                    gui.generate_yolo_baseline_tracking()
                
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
                if gui.current_step == 2:
                    gui.run_propagation()
                    
            # Export (Enter key)
            elif key == 13 or key == 10:
                if gui.current_step == 3:
                    gui.export_final_video()
                
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
