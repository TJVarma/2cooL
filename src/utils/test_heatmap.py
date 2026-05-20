# test_heat_frame.py
import os, argparse, glob, cv2, numpy as np

def frame_to_heatmap(bgr):
    # Heuristic: white/bright glow = higher heat (brightness * grayness)
    img = bgr.astype(np.float32) / 255.0
    mean = img.mean(axis=2)                  # brightness
    std  = img.std(axis=2) + 1e-6
    grayness = 1.0 - std / (mean + 1e-6)     # ~1 if channels similar (whitish)
    heat = np.clip(mean * grayness, 0.0, 1.0)
    heat = cv2.GaussianBlur(heat, (0, 0), 3)
    m, M = heat.min(), heat.max()
    if M > m:
        heat = (heat - m) / (M - m)
    return heat

def roi_weight(heat, bbox):
    H, W = heat.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1 = max(0, min(W - 1, x1));  x2 = max(0, min(W - 1, x2))
    y1 = max(0, min(H - 1, y1));  y2 = max(0, min(H - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float(heat[y1:y2, x1:x2].mean())

def autopick_heatmap(root):
    pats = ("*.mp4","*.MP4","*.mov","*.MOV","*.mkv","*.MKV","*.avi","*.AVI")
    for pat in pats:
        files = glob.glob(os.path.join(root, "**", pat), recursive=True)
        if files:
            return files[0]
    return ""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heatmap_mp4", default="", help="Path to a heatmap MP4 (optional)")
    ap.add_argument("--root", default="data_raw/heatmaps", help="Search root if --heatmap_mp4 not set")
    ap.add_argument("--frame", type=int, default=110, help="1-based frame index")
    ap.add_argument("--bbox", default="", help='Optional "x1,y1,x2,y2"')
    ap.add_argument("--save_png", default="outputs/heat_debug.png")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.save_png), exist_ok=True)
    path = args.heatmap_mp4 or autopick_heatmap(args.root)
    if not path:
        raise SystemExit("No heatmap MP4 found. Pass --heatmap_mp4 <path> or set --root to the folder.")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open heatmap video: {path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    f = args.frame if args.frame > 0 else max(1, total // 2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f - 1))
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"Cannot read frame {f} from {path}")

    heat = frame_to_heatmap(frame)
    H, W = heat.shape
    if args.bbox:
        x1, y1, x2, y2 = [float(v) for v in args.bbox.split(",")]
    else:
        # default: center 30% box
        w = W * 0.3; h = H * 0.3
        cx, cy = W / 2, H / 2
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

    score = roi_weight(heat, (x1, y1, x2, y2))
    print("Heatmap video:", path)
    print("Frame:", f, "Size:", (W, H))
    print("BBox:", (int(x1), int(y1), int(x2), int(y2)))
    print("ROI weight (0..1):", round(score, 4))

    # save a visualization for a quick look
    heat_vis = (heat * 255).astype(np.uint8)
    heat_vis = cv2.applyColorMap(heat_vis, cv2.COLORMAP_JET)
    cv2.rectangle(heat_vis, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), 2)
    cv2.imwrite(args.save_png, heat_vis)
    print("Saved heat visualization to", args.save_png)

if __name__ == "__main__":
    main()
