# src/preprocess/index_heatmaps.py
import os, re, argparse
import cv2
import pandas as pd
from tqdm import tqdm

def probe(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return dict(ok=False, fps=0.0, frames=0, width=0, height=0, dur=0.0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    dur = frames / fps if fps > 0 else 0.0
    cap.release()
    return dict(ok=True, fps=fps, frames=frames, width=width, height=height, dur=dur)

def stem_id(name):
    """
    Return (stem, numeric_id or None). Handles names like:
    237.mp4, vid_237.mp4, video-000237.mp4, 237-heat.mp4, etc.
    """
    stem = os.path.splitext(os.path.basename(name))[0]
    m = re.search(r'(\d+)', stem)
    num = int(m.group(1)) if m else None
    return stem, num

def collect(dirpath):
    files = []
    for fn in os.listdir(dirpath):
        if fn.lower().endswith(".mp4"):
            full = os.path.join(dirpath, fn)
            meta = probe(full)
            if meta["ok"]:
                st, nid = stem_id(fn)
                files.append(dict(path=full, file=fn, stem=st, id=nid, **meta))
    return pd.DataFrame(files)

def score_pair(v, h):
   
    s = 0.0
    if v["stem"] == h["stem"]: s += 0.50
    if (v["id"] is not None) and (v["id"] == h["id"]): s += 0.35
    # duration
    d1 = abs(v["dur"] - h["dur"])
    # map 0s → +0.15, 1s → +0.08, 2s → +0.03, >3s → 0
    if d1 <= 0.2: s += 0.15
    elif d1 <= 1.0: s += 0.08
    elif d1 <= 2.0: s += 0.03
    # fps
    d2 = abs(v["fps"] - h["fps"])
    if d2 <= 0.5: s += 0.05
    elif d2 <= 1.0: s += 0.03
    return min(1.0, s)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_dir", required=True)
    ap.add_argument("--heatmaps_dir", required=True)
    ap.add_argument("--out_csv", default="data/heatmap_indexxx.csv")
    args = ap.parse_args()

    vids = collect(args.videos_dir)
    heats = collect(args.heatmaps_dir)

    rows = []
    for _, v in tqdm(vids.iterrows(), total=len(vids), desc="Indexing"):
        best = None
        best_s = -1.0
        for _, h in heats.iterrows():
            s = score_pair(v, h)
            if s > best_s:
                best_s = s; best = h
        rows.append(dict(
            video=v["stem"], video_id=v["id"], video_path=v["path"],
            fps_v=v["fps"], frames_v=v["frames"], width_v=v["width"], height_v=v["height"], dur_v=v["dur"],
            heatmap_path=(best["path"] if best is not None else ""),
            fps_h=(best["fps"] if best is not None else 0.0),
            frames_h=(best["frames"] if best is not None else 0),
            width_h=(best["width"] if best is not None else 0),
            height_h=(best["height"] if best is not None else 0),
            dur_h=(best["dur"] if best is not None else 0.0),
            match_score=best_s if best is not None else 0.0
        ))

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(args.out_csv, index=False)
    print(f"Wrote {args.out_csv} with {len(out)} rows")

if __name__ == "__main__":
    main()
