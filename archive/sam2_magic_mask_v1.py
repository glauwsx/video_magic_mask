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
import tqdm

# Global settings
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SAM2_CHECKPOINT = "models/sam2_t.pt"
SAM2_CONFIG = "sam2_hiera_t.yaml"  # registered name in sam2
YOLO_CHECKPOINT = "models/yolov8m-seg.pt"  # yolov8m-seg (Medium)

# Import SAM 2 and YOLO
try:
    from sam2.build_sam import build_sam2_video_predictor
    from ultralytics import YOLO
except ImportError:
    print("Error: Could not import SAM 2 or Ultralytics YOLO. Make sure your virtual environment is active.")
    sys.exit(1)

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
        self.tool_mode = "click"  # "click" or "brush"
        self.click_type = 1  # 1: Positive, 0: Negative
        self.brush_type = "add"  # "add" or "erase"
        self.brush_radius = 15
        
        self.current_frame = 0
        self.start_frame = 0
        self.end_frame = 0
        self.prop_direction = "Both"
        
        # Play/Pause variables
        self.is_playing = False
        
        # Visual progress bar variables
        self.progress_pct = 0.0
        self.progress_msg = ""
        
        # Mouse tracking
        self.mouse_pos = (0, 0)
        self.mouse_pressed = False
        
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
        self.yolo_baseline_generated = False
        
        # Separate mask caches
        self.yolo_mask_cache = None
        self.sam_mask_cache = None
        self.refined_frames = set()
        
        # Refinement points and brush masks
        self.yolo_box_dict = {}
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
        
        self.predictor = build_sam2_video_predictor(SAM2_CONFIG, SAM2_CHECKPOINT, device=DEVICE)
        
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
        
        try:
            print("Opening native macOS AppleScript File Dialog...")
            proc = subprocess.run(applescript_cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            
            if proc.returncode == 0:
                video_path = proc.stdout.strip()
                if video_path and os.path.exists(video_path):
                    self.load_new_video(video_path)
            else:
                print("File selection canceled by user.")
        except Exception as e:
            print(f"Native macOS dialog failed: {e}")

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
        self.yolo_baseline_generated = False
        self.yolo_masks_cache.clear()
        self.yolo_box_dict.clear()
        self.points_dict.clear()
        self.labels_dict.clear()
        self.brush_masks_dict.clear()
        self.current_frame = 0
        self.start_frame = 0
        self.end_frame = self.total_frames - 1
        
        # Intercept tqdm print and show loading bar inside window
        self.progress_msg = "Initializing SAM 2 video state..."
        self.progress_pct = 0.90
        self.draw_and_show_progress()
        
        with TqdmRedirector(self, "Caching frames"):
            self.inference_state = self.predictor.init_state(
                video_path=self.temp_frames_dir,
                offload_video_to_cpu=True,
                offload_state_to_cpu=True,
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
                    "class_name": names[int(cls_id)],
                    "box": box,
                    "mask": mask_540p
                })
        self.yolo_masks_cache[frame_idx] = detections

    def select_yolo_track(self, x, y):
        frame_idx = self.current_frame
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
        first_box = None
        
        for det in detections:
            if det["track_id"] in self.selected_track_ids:
                combined = combined | det["mask"]
                if first_box is None:
                    first_box = det["box"]
                    
        self.yolo_mask_cache[f] = combined
        self.sam_mask_cache[f] = combined.copy()
        if first_box is not None:
            self.yolo_box_dict[f] = first_box
        else:
            if f in self.yolo_box_dict:
                del self.yolo_box_dict[f]

    def generate_yolo_baseline_tracking(self):
        if not self.selected_track_ids:
            print("Please select at least one object in Step 1 first!")
            return
            
        f_start = self.start_frame
        f_end = self.end_frame
        print(f"\n[YOLO+Flow Baseline] Tracking range [{f_start} -> {f_end}] starting from frame {self.current_frame}...")
        self.yolo_baseline_generated = True
        
        # Clear main mask caches in this range
        self.yolo_mask_cache[f_start : f_end + 1] = False
        self.sam_mask_cache[f_start : f_end + 1] = False
        
        # Pre-cache gray frames for Optical Flow (960x540 original)
        gray_frames = {}
        for f in range(f_start, f_end + 1):
            frame_path = os.path.join(self.temp_frames_dir, f"{f:05d}.jpg")
            img = cv2.imread(frame_path)
            gray_frames[f] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
        # Target classes (0: person, 24: backpack, 26: handbag, 28: suitcase)
        target_classes = [0, 24, 26, 28]
        
        # Initialize current frame smoothed mask (from user selection)
        curr_mask_smooth = (self.yolo_mask_cache[self.current_frame].astype(np.float32) * 255.0).astype(np.uint8)
        
        total_steps = (f_end - self.current_frame) + (self.current_frame - f_start) + 1
        step_counter = 0
        
        # --- 1. FORWARD PASS ---
        prev_mask = curr_mask_smooth.copy()
        prev_gray = gray_frames[self.current_frame]
        
        for f in range(self.current_frame + 1, f_end + 1):
            step_counter += 1
            self.progress_pct = min(1.0, step_counter / total_steps)
            self.progress_msg = f"YOLO+Flow Forward: {f}/{f_end}"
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
            
            # Save output to mask cache
            self.yolo_mask_cache[f] = prev_mask > 127
            self.sam_mask_cache[f] = prev_mask > 127
            
        # --- 2. BACKWARD PASS ---
        prev_mask = curr_mask_smooth.copy()
        prev_gray = gray_frames[self.current_frame]
        
        for f in range(self.current_frame - 1, f_start - 1, -1):
            step_counter += 1
            self.progress_pct = min(1.0, step_counter / total_steps)
            self.progress_msg = f"YOLO+Flow Backward: {f}/{f_start}"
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
            self.sam_mask_cache[f] = prev_mask > 127
            
        self.progress_pct = 0.0
        self.progress_msg = ""
        print("\n[YOLO+Flow Baseline] Generated successfully.")
        self.resync_sam2_state()

    def draw_and_show_progress(self):
        display_img = self.render_frame()
        
        # Only draw the bottom panel progress bar if the video workspace is active!
        if self.video_loaded:
            w = 280
            h = 14
            x_start = 630
            y_start = 540 + 90
            
            # Frame
            cv2.rectangle(display_img, (x_start, y_start), (x_start + w, y_start + h), (100, 100, 100), 1)
            # Fill
            fill_w = int(w * min(1.0, max(0.0, self.progress_pct)))
            if fill_w > 0:
                cv2.rectangle(display_img, (x_start, y_start), (x_start + fill_w, y_start + h), (0, 242, 254), -1)
            # Percentage
            pct_str = f"{int(self.progress_pct * 100)}%"
            cv2.putText(display_img, pct_str, (x_start + w + 10, y_start + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 242, 254), 1)
            # Msg
            if self.progress_msg:
                cv2.putText(display_img, self.progress_msg, (x_start, y_start - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)
            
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

    def draw_brush(self, x, y, is_erase):
        frame_idx = self.current_frame
        current_mask = self.sam_mask_cache[frame_idx].copy()
        
        cv2.circle(current_mask.astype(np.uint8), (x, y), self.brush_radius, 1 if not is_erase else 0, -1)
        updated_mask = current_mask > 0
        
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
        
        # 1. Register brush prompts
        for f in sorted(self.brush_masks_dict.keys()):
            self.predictor.add_new_mask(self.inference_state, frame_idx=f, obj_id=1, mask=self.brush_masks_dict[f])
            
        # 2. Register click prompts and get outputs
        current_frame_mask = None
        all_click_frames = sorted(set(self.points_dict.keys()) | {self.current_frame})
        
        for f in all_click_frames:
            if f in self.brush_masks_dict:
                continue
                
            if np.any(self.yolo_mask_cache[f]):
                _, _, mask_logits = self.predictor.add_new_mask(self.inference_state, frame_idx=f, obj_id=1, mask=self.yolo_mask_cache[f])
                if f == self.current_frame:
                    current_frame_mask = (mask_logits[0] > 0.0).cpu().numpy().squeeze()
                    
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
                    
        if current_frame_mask is not None:
            self.sam_mask_cache[self.current_frame] = current_frame_mask

    def clear_current_frame(self):
        f = self.current_frame
        if f in self.points_dict: del self.points_dict[f]
        if f in self.labels_dict: del self.labels_dict[f]
        if f in self.brush_masks_dict: del self.brush_masks_dict[f]
        if f in self.yolo_box_dict: del self.yolo_box_dict[f]
        if f in self.refined_frames:
            self.refined_frames.remove(f)
            
        self.sam_mask_cache[f] = self.yolo_mask_cache[f].copy()
        self.resync_sam2_state()
        print(f"Cleared refinements on frame {f}. Reverted to YOLO baseline.")

    def clear_sam_refinements(self):
        self.points_dict = {}
        self.labels_dict = {}
        self.brush_masks_dict = {}
        self.refined_frames.clear()
        
        self.sam_mask_cache = self.yolo_mask_cache.copy()
        if self.inference_state is not None:
            self.predictor.reset_state(self.inference_state)
        print("Cleared all SAM manual refinements. YOLO baseline intact.")

    def reset_all_states(self):
        self.selected_track_ids.clear()
        self.yolo_baseline_generated = False
        self.points_dict = {}
        self.labels_dict = {}
        self.brush_masks_dict = {}
        self.refined_frames.clear()
        self.yolo_box_dict = {}
        if self.yolo_mask_cache is not None: self.yolo_mask_cache.fill(False)
        if self.sam_mask_cache is not None: self.sam_mask_cache.fill(False)
        if self.inference_state is not None:
            self.predictor.reset_state(self.inference_state)
        print("Reset complete. All frames cleared.")

    def run_propagation(self):
        if self.inference_state is None:
            return
            
        f_start = self.start_frame
        f_end = self.end_frame
        print(f"Running propagation from frame {self.current_frame} over range [{f_start} -> {f_end}]...")
        dirs = []
        if self.prop_direction == "Forward" or self.prop_direction == "Both":
            dirs.append((False, "Forward"))
        if self.prop_direction == "Backward" or self.prop_direction == "Both":
            dirs.append((True, "Backward"))
            
        total_steps = 0
        for reverse, dname in dirs:
            if not reverse:
                total_steps += (f_end - self.current_frame)
            else:
                total_steps += (self.current_frame - f_start)
                
        if total_steps <= 0:
            print("Range requires no tracking.")
            return
            
        self.resync_sam2_state()
        step_counter = 0
        
        for reverse, dname in dirs:
            generator = self.predictor.propagate_in_video(
                self.inference_state,
                start_frame_idx=self.current_frame,
                reverse=reverse
            )
            for f_idx, obj_ids, mask_logits in generator:
                if not reverse and f_idx > f_end:
                    break
                if reverse and f_idx < f_start:
                    break
                mask = (mask_logits[0] > 0.0).cpu().numpy().squeeze()
                self.sam_mask_cache[f_idx] = mask
                self.refined_frames.add(f_idx)
                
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
        print("\nPropagation finished successfully.")
        gc.collect()
        if DEVICE.type == 'mps':
            torch.mps.empty_cache()

    def export_final_video(self):
        import queue
        import threading
        
        print("Starting 4K Edge-Refinement Exporter (Async)...")
        output_mask_path = os.path.join("masked", f"masked_{self.video_name}")
        output_preview_path = os.path.join("masked", f"preview_{self.video_name}")
        
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print("Error opening original video.")
            return
            
        radius = 8
        eps = 1e-4
        feather_size = 5
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_mask = cv2.VideoWriter(output_mask_path, fourcc, self.fps, (self.width, self.height), isColor=False)
        out_preview = cv2.VideoWriter(output_preview_path, fourcc, self.fps, (self.width, self.height), isColor=True)
        
        mask_queue = queue.Queue(maxsize=30)
        preview_queue = queue.Queue(maxsize=30)
        stop_event = threading.Event()
        
        def mask_writer():
            while not stop_event.is_set():
                item = mask_queue.get()
                if item is None:
                    break
                out_mask.write(item)
                mask_queue.task_done()
                
        def preview_writer():
            while not stop_event.is_set():
                item = preview_queue.get()
                if item is None:
                    break
                out_preview.write(item)
                preview_queue.task_done()
                
        t_mask = threading.Thread(target=mask_writer)
        t_preview = threading.Thread(target=preview_writer)
        t_mask.start()
        t_preview.start()
        
        for idx in range(self.total_frames):
            ret, frame = cap.read()
            if not ret:
                break
                
            low_res_mask = self.sam_mask_cache[idx]
            if np.any(low_res_mask):
                frame_gpu = torch.from_numpy(frame).to(DEVICE)
                guide_4k_gpu = (0.299 * frame_gpu[:, :, 2].float() + 
                                0.587 * frame_gpu[:, :, 1].float() + 
                                0.114 * frame_gpu[:, :, 0].float()).unsqueeze(0).unsqueeze(0) / 255.0
                
                mask_low_gpu = torch.from_numpy(low_res_mask).float().to(DEVICE).unsqueeze(0).unsqueeze(0)
                mask_4k_gpu = F.interpolate(mask_low_gpu, size=(self.height, self.width), mode='bilinear', align_corners=False)
                
                refined_mask_gpu = guided_filter_pytorch(guide_4k_gpu, mask_4k_gpu, radius=radius, eps=eps)
                refined_mask = np.clip(refined_mask_gpu[0, 0].cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
                
                if feather_size > 0:
                    if feather_size % 2 == 0:
                        feather_size += 1
                    refined_mask = cv2.GaussianBlur(refined_mask, (feather_size, feather_size), 0)
            else:
                refined_mask = np.zeros((self.height, self.width), dtype=np.uint8)
                
            mask_queue.put(refined_mask)
            
            # Colored preview
            preview = frame.copy()
            preview[refined_mask > 127] = [255, 255, 0]
            cv2.addWeighted(preview, 0.4, frame, 0.6, 0, preview)
            preview_queue.put(preview)
            
            self.progress_pct = (idx + 1) / self.total_frames
            self.progress_msg = f"Exporting 4K (Async): {idx+1}/{self.total_frames}"
            self.draw_and_show_progress()
            
            if idx % 30 == 0:
                gc.collect()
                if DEVICE.type == 'mps':
                    torch.mps.empty_cache()
                    
        # Stop background writer threads
        mask_queue.put(None)
        preview_queue.put(None)
        t_mask.join()
        t_preview.join()
        
        cap.release()
        out_mask.release()
        out_preview.release()
        
        self.progress_pct = 0.0
        self.progress_msg = ""
        print("\nExporter complete!")
        print(f"Saved Mask: {output_mask_path}")
        print(f"Saved Preview: {output_preview_path}")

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
            img = np.zeros((660, 960, 3), dtype=np.uint8) + 15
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
            img = np.zeros((660, 960, 3), dtype=np.uint8) + 15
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
        
        # Render overlays: YOLO baseline is Cyan, SAM/Brush refinements are Magenta
        yolo_mask = self.yolo_mask_cache[frame_idx]
        sam_mask = self.sam_mask_cache[frame_idx]
        
        if frame_idx in self.refined_frames:
            if np.any(sam_mask):
                overlay = img.copy()
                overlay[sam_mask] = [255, 0, 255]  # Magenta
                cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)
        else:
            if np.any(yolo_mask):
                overlay = img.copy()
                overlay[yolo_mask] = [255, 255, 0]  # Cyan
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
            cv2.circle(img, self.mouse_pos, self.brush_radius, (255, 255, 255), 1)
            
        # Create bottom info panel (960 x 120 px)
        info_panel = np.zeros((120, 960, 3), dtype=np.uint8) + 20
        
        # Render Interactive Buttons
        self.draw_button(info_panel, "[1] YOLO SELECT", (20, 10), (130, 40), self.current_step == 1)
        self.draw_button(info_panel, "[2] SAM REFINE", (140, 10), (250, 40), self.current_step == 2)
        self.draw_button(info_panel, "[3] EXPORT", (260, 10), (370, 40), self.current_step == 3)
        
        self.draw_button(info_panel, f"[ IN: {self.start_frame} ]", (390, 10), (480, 40), False)
        self.draw_button(info_panel, f"[ OUT: {self.end_frame} ]", (490, 10), (580, 40), False)
        
        play_txt = "PAUSE ||" if not self.is_playing else "PLAY >"
        self.draw_button(info_panel, play_txt, (595, 10), (675, 40), self.is_playing)
        
        # Action button based on Step
        if self.current_step == 1:
            self.draw_button(info_panel, "RUN YOLO+FLOW", (690, 10), (810, 40), True, is_action=True)
        elif self.current_step == 2:
            self.draw_button(info_panel, "RUN SAM TRACK", (690, 10), (810, 40), True, is_action=True)
        elif self.current_step == 3:
            self.draw_button(info_panel, "DIRECT EXPORT", (690, 10), (810, 40), True, is_action=True)
            
        # Refinement clear vs baseline reset
        self.draw_button(info_panel, "CLEAR SAM", (825, 10), (885, 40), False)
        self.draw_button(info_panel, "RESET ALL", (895, 10), (950, 40), False)
        
        # Render Mini-Timeline Bar
        timeline_y = 65
        timeline_h = 10
        tl_x_start = 50
        tl_w = 860
        
        # Draw base line
        cv2.rectangle(info_panel, (tl_x_start, timeline_y), (tl_x_start + tl_w, timeline_y + timeline_h), (50, 50, 50), -1)
        
        # Draw selected range (Cyan)
        if self.total_frames > 1:
            r_start_x = tl_x_start + int(self.start_frame / (self.total_frames - 1) * tl_w)
            r_end_x = tl_x_start + int(self.end_frame / (self.total_frames - 1) * tl_w)
            cv2.rectangle(info_panel, (r_start_x, timeline_y), (r_end_x, timeline_y + timeline_h), (254, 242, 0), -1)
            
            # Draw current frame cursor (Red)
            curr_x = tl_x_start + int(self.current_frame / (self.total_frames - 1) * tl_w)
            cv2.rectangle(info_panel, (curr_x - 2, timeline_y - 2), (curr_x + 2, timeline_y + timeline_h + 2), (0, 0, 255), -1)
            
        # Draw timeline labels
        cv2.putText(info_panel, f"In: {self.start_frame}", (tl_x_start, timeline_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (254, 242, 0), 1)
        cv2.putText(info_panel, f"Frame: {frame_idx}/{self.total_frames - 1}", (tl_x_start + tl_w // 2 - 50, timeline_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1)
        cv2.putText(info_panel, f"Out: {self.end_frame}", (tl_x_start + tl_w - 70, timeline_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (254, 242, 0), 1)
        
        # Draw help hotkey text
        help_txt = "Space: Run Track | Tab: Swap Click/Brush | Scroll: Brush Size | C: Clear Frame | ESC: Exit"
        cv2.putText(info_panel, help_txt, (tl_x_start, timeline_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)
        
        combined = np.vstack((img, info_panel))
        return combined

    def handle_mouse(self, event, x, y, flags, param):
        if not self.model_loaded:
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
            
            # 1. Click on Button Row
            if 540 + 10 <= y <= 540 + 40:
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
                    
            # 2. Click on Timeline Bar
            elif 540 + 60 <= y <= 540 + 85:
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
                    self.draw_brush(x, y, is_erase=True)
                    # Force immediate redraw on macOS
                    display_img = self.render_frame()
                    cv2.imshow("Magic Mask Studio", display_img)
                    cv2.waitKey(1)
                        
        elif event == cv2.EVENT_LBUTTONUP or event == cv2.EVENT_RBUTTONUP:
            self.mouse_pressed = False
            if self.current_step == 2 and self.tool_mode == "brush":
                self.resync_sam2_state()
                
        elif event == cv2.EVENT_MOUSEMOVE:
            # Dragging on Timeline Bar
            if self.mouse_pressed and (540 + 60 <= y <= 540 + 85):
                tl_x_start = 50
                tl_w = 860
                if tl_x_start <= x <= tl_x_start + tl_w:
                    pct = (x - tl_x_start) / float(tl_w)
                    self.current_frame = int(pct * (self.total_frames - 1))
                    self.current_frame = max(0, min(self.total_frames - 1, self.current_frame))
            # Dragging brush on image
            elif self.mouse_pressed and y < 540 and self.current_step == 2 and self.tool_mode == "brush":
                self.draw_brush(x, y, is_erase=(self.brush_type == "erase"))
                # Force immediate redraw on macOS during drag!
                display_img = self.render_frame()
                cv2.imshow("Magic Mask Studio", display_img)
                cv2.waitKey(1)

def main():
    gui = MagicMaskGUI()
    
    cv2.namedWindow("Magic Mask Studio", cv2.WINDOW_AUTOSIZE)
    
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
                
            # Global YOLO Baseline Generation Trigger
            elif key == ord('g') or key == ord('G'):
                if gui.current_step == 1:
                    gui.generate_yolo_baseline_tracking()
                
            # Range configuration
            elif key == ord('['):
                gui.start_frame = gui.current_frame
                print(f"Start Frame set to: {gui.start_frame}")
            elif key == ord(']'):
                gui.end_frame = gui.current_frame
                print(f"End Frame set to: {gui.end_frame}")
                    
            # Scroll simulation keys
            elif key == ord('-') or key == ord('_'):
                if gui.current_step == 2 and gui.tool_mode == "brush":
                    gui.brush_radius = max(1, gui.brush_radius - 2)
            elif key == ord('+') or key == ord('='):
                if gui.current_step == 2 and gui.tool_mode == "brush":
                    gui.brush_radius = min(100, gui.brush_radius + 2)
                    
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
