# src/utils/heatmap_video_utils.py
import cv2, numpy as np

def frame_to_heatmap(bgr):
    img = bgr.astype(np.float32) / 255.0
    mean = img.mean(axis=2)
    std  = img.std(axis=2) + 1e-6
    grayness = 1.0 - std / (mean + 1e-6)
    heat = np.clip(mean * grayness, 0.0, 1.0)
    heat = cv2.GaussianBlur(heat, (0, 0), 3)
    m, M = float(heat.min()), float(heat.max())
    if M > m: heat = (heat - m) / (M - m)
    return heat

def map_frame_video_to_heat(i_video_1based, frames_v, fps_v, frames_h, fps_h, method, scale, offset_h_frames=0):
    i = max(1, int(i_video_1based))
    if method == "time" and fps_v > 0 and fps_h > 0:
        h = int(round((i - 1) * (fps_h / fps_v))) + 1 + int(offset_h_frames)
    else:
        if frames_v <= 1 or frames_h <= 1:
            h = 1 + int(offset_h_frames)
        else:
            h = int(round((i - 1) * (frames_h - 1) / (frames_v - 1))) + 1 + int(offset_h_frames)
    return max(1, min(int(h), max(int(frames_h), 1)))

def read_heat_frame(cap, idx_1based):
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(idx_1based - 1)))
    ok, frame = cap.read()
    if not ok: return None
    return frame_to_heatmap(frame)

def roi_weight(heat, bbox_xyxy):
    H, W = heat.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    x1 = max(0, min(W-1, x1)); x2 = max(0, min(W-1, x2))
    y1 = max(0, min(H-1, y1)); y2 = max(0, min(H-1, y2))
    if x2 <= x1 or y2 <= y1: return 0.0
    return float(heat[y1:y2, x1:x2].mean())
