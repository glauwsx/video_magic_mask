import os
import sys
import time
import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import gc
import queue
import threading
from ultralytics import YOLO

def guided_filter_pytorch(guide, src, radius, eps):
    # guide: (1, 1, H, W) tensor, float32, range [0, 1]
    # src: (1, 1, H, W) tensor, float32, range [0, 1]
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

def reader_worker(video_path, input_queue, target_total, stop_event):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Reader thread error: Could not open video file.")
        input_queue.put((None, None))
        return
        
    try:
        for idx in range(target_total):
            if stop_event.is_set():
                break
            ret, frame = cap.read()
            if not ret:
                break
            input_queue.put((idx, frame))
    except Exception as e:
        print(f"Reader thread error: {e}")
    finally:
        cap.release()
        input_queue.put((None, None)) # Sentinel

def writer_worker(out_mask, output_queue, target_total, stop_event):
    try:
        written_count = 0
        while written_count < target_total and not stop_event.is_set():
            idx, mask = output_queue.get()
            if idx is None:
                break
            out_mask.write(mask)
            written_count += 1
    except Exception as e:
        print(f"Writer thread error: {e}")

def main():
    parser = argparse.ArgumentParser(description="Advanced YOLOv8-seg and Optical Flow Video Masking")
    parser.add_argument("--max-frames", type=int, default=1440, help="Maximum number of frames to process")
    parser.add_argument("--video-path", type=str, default="original/DJI_20260225112501_0164_D.MP4", help="Path to input video")
    parser.add_argument("--output-mask", type=str, default=None, help="Path to output mask video")
    parser.add_argument("--classes", type=str, required=True, help="Comma-separated YOLO class IDs to segment (e.g. 0,28)")
    parser.add_argument("--model", type=str, default="models/yolov8m-seg.pt", help="YOLOv8 segment model path")
    parser.add_argument("--conf", type=float, default=0.15, help="YOLOv8 confidence threshold")
    parser.add_argument("--alpha", type=float, default=0.70, help="Temporal blend alpha (higher = trust current frame more)")
    args = parser.parse_args()

    # Parse target classes
    target_classes = [int(x.strip()) for x in args.classes.split(",") if x.strip()]

    # Dynamic output naming: prefixing with "masked_" in the "masked" directory
    output_mask_path = args.output_mask
    if not output_mask_path:
        video_dir, video_name = os.path.split(args.video_path)
        output_mask_path = os.path.join("masked", f"masked_{video_name}")

    os.makedirs("masked", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    print(f"Reading video from: {args.video_path}")
    cap = cv2.VideoCapture(args.video_path)
    if not cap.isOpened():
        print("Error: Could not open video file.")
        sys.exit(1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target_total = min(args.max_frames, total_frames)
    cap.release()

    # Define target low resolution for tracking and Optical Flow
    track_width = 960
    track_height = 540

    print(f"Original Video: {width}x{height} @ {fps:.2f} fps. Total Frames: {total_frames}")
    print(f"Tracking & Optical Flow Resolution: {track_width}x{track_height} (16:9 downscale)")

    # Check GPU availability for PyTorch
    torch_device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"PyTorch using device: {torch_device}")

    # Load YOLOv8-seg model
    print(f"Loading YOLOv8-seg model ({args.model})...")
    yolo_model = YOLO(args.model)

    # Pre-verification: Verify target classes are detected on frame 0
    cap_temp = cv2.VideoCapture(args.video_path)
    ret_temp, frame_temp = cap_temp.read()
    cap_temp.release()
    if not ret_temp:
        print("Error: Could not read frame 0 from video.")
        sys.exit(1)
        
    frame_temp_low = cv2.resize(frame_temp, (track_width, track_height), interpolation=cv2.INTER_AREA)
    yolo_temp_results = yolo_model.predict(
        frame_temp_low, 
        conf=args.conf, 
        device=torch_device, 
        verbose=False, 
        classes=target_classes
    )
    if yolo_temp_results[0].masks is None or len(yolo_temp_results[0].boxes) == 0:
        print(f"\n❌ Error: YOLOv8-seg did not detect any of your requested objects (classes: {target_classes}) in frame 0. Exiting.")
        sys.exit(1)
    print(f"Success: YOLOv8-seg detected target classes in frame 0. Starting pipeline...")

    # Video Writer (outputting original 4K size)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_mask = cv2.VideoWriter(output_mask_path, fourcc, fps, (width, height), isColor=False)

    # Initialize queues and threading variables
    input_queue = queue.Queue(maxsize=16)
    output_queue = queue.Queue(maxsize=16)
    stop_event = threading.Event()

    # Start reader thread
    reader_thread = threading.Thread(
        target=reader_worker,
        args=(args.video_path, input_queue, target_total, stop_event)
    )
    reader_thread.start()

    # Start writer thread
    writer_thread = threading.Thread(
        target=writer_worker,
        args=(out_mask, output_queue, target_total, stop_event)
    )
    writer_thread.start()

    print("Running YOLOv8-seg & Optical Flow Temporal Smoothing pipeline...")
    start_time = time.time()
    
    prev_gray = None
    prev_mask_smooth = None
    processed_count = 0

    # NOTE: target_classes comes from the --classes argument (parsed above and
    # validated on frame 0). Do NOT hardcode it here or the CLI flag is ignored.
    try:
        while processed_count < target_total:
            idx, frame = input_queue.get()
            if idx is None:
                break
                
            # 1. Low-res frame for YOLO & Optical Flow
            frame_low = cv2.resize(frame, (track_width, track_height), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(frame_low, cv2.COLOR_BGR2GRAY)

            # 2. Run YOLOv8-seg on current low-res frame
            yolo_results = yolo_model.predict(
                frame_low, 
                conf=args.conf, 
                device=torch_device, 
                verbose=False, 
                classes=target_classes
            )
            yolo_result = yolo_results[0]
            
            # Combine detected masks on GPU
            if yolo_result.masks is not None:
                # Shape (N, H_mask, W_mask) on MPS GPU
                masks_tensor = yolo_result.masks.data
                combined_mask_low_gpu = torch.any(masks_tensor > 0.5, dim=0).float().unsqueeze(0).unsqueeze(0)
                # Interpolate to 960x540
                combined_mask_low_gpu = F.interpolate(
                    combined_mask_low_gpu, 
                    size=(track_height, track_width), 
                    mode='bilinear', 
                    align_corners=False
                )
            else:
                combined_mask_low_gpu = torch.zeros((1, 1, track_height, track_width), device=torch_device)

            # 3. Optical Flow Temporal Smoothing (Gunnar Farneback)
            if prev_gray is not None and prev_mask_smooth is not None:
                # Calculate optical flow from t-1 to t
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None,
                    pyr_scale=0.5, levels=3, winsize=15,
                    iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                )
                
                # Warp the previous mask
                h, w = gray.shape
                flow_map_x, flow_map_y = np.meshgrid(np.arange(w), np.arange(h))
                map_x = (flow_map_x + flow[:, :, 0]).astype(np.float32)
                map_y = (flow_map_y + flow[:, :, 1]).astype(np.float32)
                warped_mask = cv2.remap(prev_mask_smooth, map_x, map_y, cv2.INTER_LINEAR)
                
                # Convert warped mask to GPU tensor
                warped_mask_gpu = torch.from_numpy(warped_mask).float().to(torch_device).unsqueeze(0).unsqueeze(0) / 255.0
                
                # Exponential blend: smooth_t = alpha * current + (1 - alpha) * warped
                combined_mask_low_gpu = args.alpha * combined_mask_low_gpu + (1.0 - args.alpha) * warped_mask_gpu

            # Save smoothed mask and grayscale image for next frame's history
            prev_mask_smooth = (combined_mask_low_gpu[0, 0] * 255.0).cpu().numpy().astype(np.uint8)
            prev_gray = gray

            # 4. Upload original BGR frame to GPU for Guided Filter
            frame_gpu = torch.from_numpy(frame).to(torch_device)
            guide_4k_gpu = (0.299 * frame_gpu[:, :, 2].float() + 
                            0.587 * frame_gpu[:, :, 1].float() + 
                            0.114 * frame_gpu[:, :, 0].float()).unsqueeze(0).unsqueeze(0) / 255.0
            
            # 5. GPU-native Upscale to 4K
            mask_4k_gpu = F.interpolate(combined_mask_low_gpu, size=(height, width), mode='bilinear', align_corners=False)
            
            # 6. GPU-native Guided Filter Edge Reconstruction
            refined_mask_gpu = guided_filter_pytorch(guide_4k_gpu, mask_4k_gpu, radius=8, eps=1e-4)
            
            # 7. Download refined mask back to CPU (Only 1 channel)
            refined_mask = np.clip(refined_mask_gpu[0, 0].cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            
            # 8. Light feathering (Gaussian blur) on CPU
            soft_mask = cv2.GaussianBlur(refined_mask, (5, 5), 0)
            
            # Push to output queue for the writer thread
            output_queue.put((idx, soft_mask))
            processed_count += 1
            
            if processed_count % 20 == 0 or processed_count == target_total:
                elapsed = time.time() - start_time
                fps_processing = processed_count / elapsed if elapsed > 0 else 0
                eta = (target_total - processed_count) / fps_processing if fps_processing > 0 else 0
                print(f"YOLO-Flow Masking Progress: {processed_count}/{target_total} | Speed: {fps_processing:.1f} fps | ETA: {eta:.1f}s")
                sys.stdout.flush()

            # Active memory management
            del frame_gpu, guide_4k_gpu, mask_4k_gpu, refined_mask_gpu, refined_mask, soft_mask
            if idx % 10 == 0:
                gc.collect()
                if torch_device == 'mps':
                    torch.mps.empty_cache()
                    
    except Exception as e:
        print(f"Error during fusion processing: {e}")
        stop_event.set()
        sys.stdout.flush()
    finally:
        # Signals threads to stop
        stop_event.set()
        
        # Drain queues if blocked
        while not input_queue.empty():
            try:
                input_queue.get_nowait()
            except queue.Empty:
                break
        while not output_queue.empty():
            try:
                output_queue.get_nowait()
            except queue.Empty:
                break
                
        # Put final sentinel for writer just in case
        output_queue.put((None, None))
        
        # Wait for threads to clean up
        reader_thread.join()
        writer_thread.join()
        out_mask.release()

    print(f"Successfully saved YOLO-Flow mask video to: {output_mask_path}")
    sys.stdout.flush()

if __name__ == "__main__":
    main()
