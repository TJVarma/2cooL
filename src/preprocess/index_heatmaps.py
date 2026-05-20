# src/preprocess/index_heatmap_videos.py
import os, re, argparse
from glob import glob
import cv2
import pandas as pd

VIDEO_EXTS = ("*.mp4","*.MP4","*.mov","*.MOV","*.mkv","*.MKV","*.avi","*.AVI")

def list_video_stems(vdir):
    paths = []
    for ext in VIDEO_EXTS:
        paths += glob(os.path.join(vdir, ext))
    stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    return sorted(set(stems)), {os.path.splitext(os.path.basename(p))[0]: p for p in paths}

def scan_heatmap_videos(hdir):
    cand = []
    for root, _, files in os.walk(hdir):
        for f in files:
            if any(f.endswith(ext[1:]) for ext in VIDEO_EXTS):
                p = os.path.join(root, f)
                stem = os.path.splitext(f)[0]
                cand.append((p, stem))
    return cand

def norm(s): return re.sub(r"[^a-z0-9]", "", s.lower())
def digits(s):
    d = re.findall(r"\d+", s)
    return "".join(d) if d else ""

def best_match(vid_stem, hm_list):
    nv, dv = norm(vid_stem), digits(vid_stem)
    # exact-ish name containment
    same = [(p, s) for (p, s) in hm_list if nv in norm(s) or norm(s) in nv]
    if same: return same[0][0]
    # digit-tail match
    if dv:
        for k in (6,5,4,3,2):
            tail = dv[-k:]
            hits = [(p,s) for (p,s) in hm_list if digits(s).endswith(tail)]
            if hits: return hits[0][0]
    # suffixes like *_heat, *_gaze, *_hm
    suff = [(p, s) for (p, s) in hm_list if any(x in s.lower() for x in ("heat","gaze","hm")) and nv[:6] in norm(s)]
    if suff: return suff[0][0]
    return ""

def probe(path):
    if not path: return 0.0, 0
    cap = cv2.VideoCapture(path)
    if not cap.isOpened(): return 0.0, 0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return fps, frames

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_dir", required=True)
    ap.add_argument("--heatmaps_dir", required=True)
    ap.add_argument("--out_csv", default="data/heatmap_index.csv")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    stems, vidmap = list_video_stems(args.videos_dir)
    hm_list = scan_heatmap_videos(args.heatmaps_dir)

    rows = []
    for s in stems:
        hm = best_match(s, hm_list)
        v_fps, v_n = probe(vidmap[s])
        h_fps, h_n = probe(hm)
        ok = bool(hm) and h_n > 0 and abs(h_n - v_n) <= max(3, int(0.05 * max(v_n, 1)))
        rows.append({
            "video": s,
            "video_path": vidmap[s],
            "heatmap_path": hm,
            "fps_video": v_fps, "frames_video": v_n,
            "fps_heat": h_fps,  "frames_heat": h_n,
            "rough_match_ok": int(ok)
        })

    df = pd.DataFrame(rows).sort_values("video")
    df.to_csv(args.out_csv, index=False)
    print(f"Wrote {args.out_csv} with {len(df)} rows")
    print(f"Matched heatmap videos for {(df.heatmap_path!='').sum()}/{len(df)}; "
          f"rough frame-count match OK for {(df.rough_match_ok==1).sum()}/{len(df)}")
