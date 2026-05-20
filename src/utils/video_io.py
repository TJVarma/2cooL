# src/utils/video_io.py
import os, sys, cv2, argparse
from glob import glob
import pandas as pd

VIDEO_EXTS = ("*.mp4","*.MP4","*.mov","*.MOV","*.mkv","*.MKV","*.avi","*.AVI")

def probe_video(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return {"fps": fps, "frames": frames, "width": width, "height": height}

def find_videos(videos_dir: str, recursive: bool = False):
    vids = []
    globs = (os.path.join(videos_dir, "**", ext) if recursive else os.path.join(videos_dir, ext)
             for ext in VIDEO_EXTS)
    for pat in globs:
        vids.extend(glob(pat, recursive=recursive))
    return sorted(vids)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_dir", required=True)
    ap.add_argument("--out_csv", default="data/metadata.csv")
    ap.add_argument("--recursive", action="store_true")
    ap.add_argument("--dedup_by_stem", action="store_true",
                    help="Keep only the first occurrence per base filename")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    vpaths = find_videos(args.videos_dir, args.recursive)
    if not vpaths:
        print(f"No videos found under: {args.videos_dir}", file=sys.stderr)
        sys.exit(1)

    rows = []
    for vpath in vpaths:
        vid = os.path.splitext(os.path.basename(vpath))[0]
        try:
            stats = probe_video(vpath)
            stats.update({"video": vid, "path": vpath})
            rows.append(stats)
        except Exception as e:
            print(f"[WARN] Skipping {vpath}: {e}", file=sys.stderr)

    df = pd.DataFrame(rows)
    if args.dedup_by_stem:
        df = df.sort_values("path").drop_duplicates(subset=["video"], keep="first")

    df.to_csv(args.out_csv, index=False)
    print(f"Wrote {args.out_csv} with {len(df)} rows")

if __name__ == "__main__":
    main()
