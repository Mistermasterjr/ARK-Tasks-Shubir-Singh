import glob
import os
import time
import cv2
import numpy as np
from ultralytics import YOLO


SEGMENT_MAP = {
    (1, 1, 1, 1, 1, 1, 0): '0',
    (0, 1, 1, 0, 0, 0, 0): '1',
    (1, 1, 0, 1, 1, 0, 1): '2',
    (1, 1, 1, 1, 0, 0, 1): '3',
    (0, 1, 1, 0, 0, 1, 1): '4',
    (1, 0, 1, 1, 0, 1, 1): '5',
    (1, 0, 1, 1, 1, 1, 1): '6',
    (1, 1, 1, 0, 0, 0, 0): '7',
    (1, 1, 1, 1, 1, 1, 1): '8',
    (1, 1, 1, 1, 0, 1, 1): '9',
}

SEGMENT_RATIOS=[
    (0.50, 0.12),  #a
    (0.80, 0.30),  #b
    (0.80, 0.70),  #c
    (0.50, 0.88),  #d
    (0.20, 0.70),  #e
    (0.20, 0.30),  #f
    (0.50, 0.50),  #g
]


def lock_on_with_yolo(model, frame):
    
    results = model.predict(source=frame, imgsz=640, conf=0.35, verbose=False)
    locked_items = []

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        locked_items.append({'label': label, 'box': (x1, y1, x2, y2)})

    
    locked_items.sort(key=lambda item: item['box'][0])

   
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ref_patch, ref_coords = None, None
    if locked_items:
        x1, y1, x2, y2 = locked_items[0]['box']
        ry1, ry2 = max(0, y1 - 35), max(10, y1 - 10)
        rx1, rx2 = max(0, x1), min(gray.shape[1], x1 + 80)
        if ry2 > ry1 and rx2 > rx1:
            ref_coords = (rx1, ry1, rx2, ry2)
            ref_patch = gray[ry1:ry2, rx1:rx2].copy()

    return locked_items, ref_patch, ref_coords


def is_camera_bumped(gray_frame, ref_patch, ref_coords, diff_threshold=28.0):
    
    if ref_patch is None or ref_coords is None:
        return False
    rx1, ry1, rx2, ry2 = ref_coords
    curr_patch = gray_frame[ry1:ry2, rx1:rx2]
    if curr_patch.shape != ref_patch.shape:
        return True
    mean_diff = np.mean(cv2.absdiff(curr_patch, ref_patch))
    return mean_diff > diff_threshold


def read_digits_fast(gray_frame, locked_items):
    
    reading = ""

    for item in locked_items:
        label = item['label']
        x1, y1, x2, y2 = item['box']

        if label not in '0123456789':
            reading += label
            continue

        w, h = x2 - x1, y2 - y1
        if w < 0.35 * h:
            reading += '1'
            continue

        roi = gray_frame[y1:y2, x1:x2]
        if roi.size == 0:
            reading += '?'
            continue

        
        border_mean = (np.mean(roi[0, :]) + np.mean(roi[-1, :])) / 2.0
        center_mean = np.mean(roi[int(0.2*h):int(0.8*h), int(0.2*w):int(0.8*w)])
        if border_mean > center_mean + 15:
            roi = 255 - roi

        _, binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        bits = []
        for rx, ry in SEGMENT_RATIOS:
            cx = int(rx * w)
            cy = int(ry * h)
            patch = binary[max(0, cy - 2):min(h, cy + 3), max(0, cx - 2):min(w, cx + 3)]
            is_on = 1 if np.mean(patch) > 127 else 0
            bits.append(is_on)

        reading += SEGMENT_MAP.get(tuple(bits), '?')

    return reading


def run_hybrid_video_demo(model_path, sample_image_path, total_frames=60):
    
    model = YOLO(model_path, task="detect")
    base_frame = cv2.imread(sample_image_path)
    h, w, _ = base_frame.shape

    
    shift_matrix = np.float32([[1, 0, 40], [0, 1, 25]])
    bumped_frame = cv2.warpAffine(base_frame, shift_matrix, (w, h))

    locked_boxes = []
    ref_patch, ref_coords = None, None
    state = "LOCK_ON"
    frame_times_ms = []

    print(f"Starting {total_frames}-frame Hybrid Edge Pipeline simulation...\n")

    for frame_idx in range(1, total_frames + 1):
        
        frame = base_frame if frame_idx < 30 else bumped_frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        t0 = time.perf_counter()

        
        if state == "LOCK_ON" or is_camera_bumped(gray, ref_patch, ref_coords):
            reason = "Startup" if frame_idx == 1 else "Camera Bump Detected!"
            locked_boxes, ref_patch, ref_coords = lock_on_with_yolo(model, frame)
            reading = read_digits_fast(gray, locked_boxes)
            state = "FAST_TRACK"
            dt_ms = (time.perf_counter() - t0) * 1000
            frame_times_ms.append(dt_ms)
            print(f"Frame {frame_idx:02d} [STATE 1: YOLO LOCK-ON ({reason})] -> Reading: {reading} | Time: {dt_ms:.2f} ms")
        else:
            reading = read_digits_fast(gray, locked_boxes)
            
            if '?' in reading:
                locked_boxes, ref_patch, ref_coords = lock_on_with_yolo(model, frame)
                reading = read_digits_fast(gray, locked_boxes)
            dt_ms = (time.perf_counter() - t0) * 1000
            frame_times_ms.append(dt_ms)

            
            if frame_idx in (2, 15, 29, 31, 45, 60):
                print(f"Frame {frame_idx:02d} [STATE 2: FAST OPENCV]              -> Reading: {reading} | Time: {dt_ms:.3f} ms")

    avg_ms = np.mean(frame_times_ms)
    effective_fps = 1000.0 / avg_ms
    print(f"\n--- Pipeline Summary ({total_frames} Frames) ---")
    print(f"Average Latency per Frame: {avg_ms:.2f} ms")
    print(f"Effective Throughput:      {effective_fps:.1f} FPS (Target: >= 30 FPS)")


if __name__ == "__main__":
    val_images = sorted(glob.glob("Dataset/**/images/val/*.*", recursive=True))
    run_hybrid_video_demo("best_int8.tflite", val_images[0], total_frames=60)
