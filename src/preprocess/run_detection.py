# src/preprocess/run_detection.py
"""
Runs YOLOv8 detection + tracking (ByteTrack) and saves per-video JSON:
[
  {"frame": 1, "class_id": 0, "category": "pedestrian", "conf": 0.91,
   "bbox_xyxy": [x1,y1,x2,y2], "track_id": 12},
  ...
]
"""
import os
import json
import argparse
from glob import glob

import cv2  # noqa: F401  (ensures OpenCV is present; not used directly here)
from ultralytics import YOLO


VIDEO_EXTS = ("*.mp4", "*.MP4", "*.mov", "*.MOV", "*.mkv", "*.MKV", "*.avi", "*.AVI")

# Map COCO class indices (YOLOv8 default) to our categories
ANIMAL_IDS = {16, 17, 18, 19, 20, 21, 22, 23, 24, 25}  # bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe
COCO_TO_CAT = {
    0: "pedestrian",  # person
    1: "bicycle",
    2: "vehicle",     # car
    3: "vehicle",     # motorcycle (proxy for scooter)
    5: "vehicle",     # bus
    7: "vehicle",     # truck
}
# add animals
for aid in ANIMAL_IDS:
    COCO_TO_CAT[aid] = "animal"


def list_videos(videos_dir: str):
    paths = []
    for ext in VIDEO_EXTS:
        paths.extend(glob(os.path.join(videos_dir, ext)))
    return sorted(paths)


def process_video(model, vpath: str, out_json: str, tracker: str | None, imgsz: int, conf: float, device: str):
    entries = []
    frame_idx = 0

    # persist=True to keep track IDs; stream=True yields per-frame results
    kwargs = dict(source=vpath, stream=True, imgsz=imgsz, conf=conf, verbose=False, persist=True, device=device)
    if tracker:
        kwargs["tracker"] = tracker

    results = model.track(**kwargs)
    for r in results:
        frame_idx += 1
        if not hasattr(r, "boxes") or r.boxes is None:
            continue
        boxes = r.boxes
        cls = boxes.cls.cpu().numpy().tolist() if boxes.cls is not None else []
        confs = boxes.conf.cpu().numpy().tolist() if boxes.conf is not None else []
        xyxy = boxes.xyxy.cpu().numpy().tolist() if boxes.xyxy is not None else []
        tids = boxes.id.cpu().numpy().tolist() if getattr(boxes, "id", None) is not None else [None] * len(cls)

        for c, p, bb, tid in zip(cls, confs, xyxy, tids):
            c = int(c)
            if c not in COCO_TO_CAT:
                continue
            entries.append({
                "frame": int(frame_idx),
                "class_id": c,
                "category": COCO_TO_CAT[c],
                "conf": float(p),
                "bbox_xyxy": [float(x) for x in bb],
                "track_id": int(tid) if tid is not None else -1
            })

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(entries, f)
    print(f"[OK] {os.path.basename(vpath)} -> {out_json} ({len(entries)} objects)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_dir", required=True, help="Directory with input videos")
    ap.add_argument("--out_dir", default="data/detections", help="Where to write per-video JSONs")
    ap.add_argument("--model", default="yolov8n.pt", help="Ultralytics model file or name")
    ap.add_argument("--tracker", default="bytetrack.yaml", help="Tracker config (e.g., 'bytetrack.yaml'); empty to disable")
    ap.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    ap.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    ap.add_argument("--device", default="auto", help="'cpu', 'cuda', or 'auto'")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    model = YOLO(args.model)

    vpaths = list_videos(args.videos_dir)
    if not vpaths:
        raise SystemExit(f"No videos found under {args.videos_dir}")

    for vpath in vpaths:
        vid = os.path.splitext(os.path.basename(vpath))[0]
        out_json = os.path.join(args.out_dir, f"{vid}.json")
        if os.path.exists(out_json):
            print(f"[SKIP] {vid} (exists)")
            continue
        try:
            process_video(model, vpath, out_json, tracker=args.tracker or None,
                          imgsz=args.imgsz, conf=args.conf, device=args.device)
        except Exception as e:
            print(f"[ERR ] {vid}: {e}")


if __name__ == "__main__":
    main()
