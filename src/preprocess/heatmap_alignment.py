# src/preprocess/build_heatmap_alignment.py
"""
Create a per-video mapping from driving-video frame index -> heatmap-video frame index.
Handles different FPS / frame counts by aligning in TIME, not raw index.

Inputs:
  - data/metadata.csv            (from video_io.py)
  - data/heatmap_index.csv       (from index_heatmap_videos.py / your index script)

Output:
  - data/heatmap_align.csv  with columns:
      video, video_path, heatmap_path,
      fps_video, frames_video, fps_heat, frames_heat,
      duration_v, duration_h, method, scale, offset_h_frames
"""
import argparse, os, pandas as pd, math

def choose_method(frames_v, fps_v, frames_h, fps_h):
    # Prefer duration-based alignment when both FPS are valid
    dur_v = frames_v / max(fps_v, 1e-6) if frames_v > 0 else 0.0
    dur_h = frames_h / max(fps_h, 1e-6) if frames_h > 0 else 0.0
    if dur_v > 0 and dur_h > 0:
        ratio = abs(dur_v - dur_h) / max(dur_v, dur_h)
        # If durations within 15%, time-based is sensible
        method = "time" if ratio <= 0.15 else "linear"
    else:
        method = "linear"
    return method, dur_v, dur_h

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="data/metadata.csv")
    ap.add_argument("--index_csv", default="data/heatmap_index.csv")
    ap.add_argument("--out_csv", default="data/heatmap_align.csv")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    meta = pd.read_csv(args.metadata)         # cols: video, path, fps, frames, ...
    idx  = pd.read_csv(args.index_csv)        # cols from your index script

    # normalize expected column names from your indexer
    # we expect: video_path, heatmap_path, fps_video, frames_video, fps_heat, frames_heat
    if "video_path" not in idx.columns and "path" in meta.columns:
        # merge using meta.path; your index file already has video_path, so merge anyway
        pass

    # Ensure we have video_path in the index table
    meta_small = meta[["video", "path", "fps", "frames"]].rename(
        columns={"path":"video_path","fps":"fps_video","frames":"frames_video"}
    )
    if "video_path" not in idx.columns:
        idx = idx.merge(meta_small, on="video", how="left")

    # If your index already contains fps_* and frames_* keep them; otherwise add from meta
    for col in ["fps_video","frames_video"]:
        if col not in idx.columns:
            idx[col] = meta_small.set_index("video").loc[idx["video"], col].values

    rows = []
    for _, r in idx.iterrows():
        video = r["video"]
        vpath = r.get("video_path", "")
        hpath = r.get("heatmap_path", "") if "heatmap_path" in idx.columns else r.get("heatmap_path", "")
        fps_v = float(r.get("fps_video", 0.0))
        fps_h = float(r.get("fps_heat", 0.0))
        frames_v = int(r.get("frames_video", 0))
        frames_h = int(r.get("frames_heat", 0))

        method, dur_v, dur_h = choose_method(frames_v, fps_v, frames_h, fps_h)

        # Linear mapping (frame space):  h_i = round((i-1) * (H-1)/(V-1)) + 1
        # Time mapping:  t = (i-1)/fps_v  ->  h_i = round(t*fps_h) + 1
        if method == "time" and fps_v > 0 and fps_h > 0:
            scale = fps_h / fps_v    # heat frames per video frame in time
        else:
            # fallback to linear if fps are unreliable
            scale = (frames_h - 1) / max(frames_v - 1, 1) if frames_v > 1 and frames_h > 1 else 1.0

        rows.append({
            "video": video,
            "video_path": vpath,
            "heatmap_path": hpath if isinstance(hpath, str) else "",
            "fps_video": fps_v,
            "frames_video": frames_v,
            "fps_heat": fps_h,
            "frames_heat": frames_h,
            "duration_v": dur_v,
            "duration_h": dur_h,
            "method": method,
            "scale": scale,
            "offset_h_frames": 0  # keep zero for now; can tune later if needed
        })

    out = pd.DataFrame(rows)
    out.to_csv(args.out_csv, index=False)
    print(f"Wrote {args.out_csv} with {len(out)} rows")
    print("Methods used:", out["method"].value_counts().to_dict())

if __name__ == "__main__":
    main()
