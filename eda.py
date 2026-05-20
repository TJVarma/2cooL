# make_eda_charts.py
# Generates EDA figures from your 2COOOL CSVs.
# Inputs (expected paths):
#   data/metadata.csv
#   data/heatmap_align.csv   (optional but recommended)
# Notes: Uses matplotlib only; one plot per figure; no custom colors.

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("figs", exist_ok=True)

def read_csv_safe(p):
    try:
        return pd.read_csv(p)
    except Exception as e:
        print(f"[skip] {p}: {e}")
        return None

meta   = read_csv_safe("data/metadata.csv")
halign = read_csv_safe("data/heatmap_align.csv")

# 1) Clip length histogram (seconds)
if meta is not None:
    cols = {c.lower(): c for c in meta.columns}
    frames_col = cols.get("frames") or cols.get("n_frames") or cols.get("frame_count")
    fps_col    = cols.get("fps") or cols.get("frame_rate") or cols.get("framerate")
    if frames_col is not None:
        frames = pd.to_numeric(meta[frames_col], errors="coerce")
        if fps_col is not None:
            fps = pd.to_numeric(meta[fps_col], errors="coerce").replace(0, np.nan)
            secs = (frames / fps).replace([np.inf, -np.inf], np.nan)
        else:
            secs = frames / 30.0
        secs = secs.dropna()
        if len(secs) > 0:
            plt.figure(figsize=(8,5))
            plt.hist(secs, bins=30)
            plt.xlabel("Clip length (seconds)")
            plt.ylabel("Count")
            plt.title("Distribution of Clip Lengths")
            plt.tight_layout(); plt.savefig("eda_clip_length_seconds_hist.png", dpi=220); plt.close()
            print("✔ eda_clip_length_seconds_hist.png")

# 2) FPS histogram
if meta is not None:
    cols = {c.lower(): c for c in meta.columns}
    fps_col = cols.get("fps") or cols.get("frame_rate") or cols.get("framerate")
    if fps_col is not None:
        fps = pd.to_numeric(meta[fps_col], errors="coerce").dropna()
        if len(fps) > 0:
            plt.figure(figsize=(8,5))
            plt.hist(fps, bins=20)
            plt.xlabel("Frames per Second (FPS)")
            plt.ylabel("Count")
            plt.title("FPS Distribution")
            plt.tight_layout(); plt.savefig("eda_fps_hist.png", dpi=220); plt.close()
            print("✔ eda_fps_hist.png")

# 3) Resolution scatter (Width vs Height)
if meta is not None:
    cols = {c.lower(): c for c in meta.columns}
    w_col = cols.get("width") or cols.get("w")
    h_col = cols.get("height") or cols.get("h")
    if w_col is not None and h_col is not None:
        w = pd.to_numeric(meta[w_col], errors="coerce")
        h = pd.to_numeric(meta[h_col], errors="coerce")
        mask = ~(w.isna() | h.isna())
        if mask.sum() > 0:
            wx = w[mask].to_numpy(); hy = h[mask].to_numpy()
            # tiny jitter so dense clusters are visible
            rng = np.random.default_rng(0)
            jx = wx + rng.normal(0, 4, size=len(wx))
            jy = hy + rng.normal(0, 4, size=len(hy))
            plt.figure(figsize=(6,6))
            plt.scatter(jx, jy, s=8, alpha=0.7)
            plt.xlabel("Width (px)")
            plt.ylabel("Height (px)")
            plt.title("Resolution Scatter")
            plt.tight_layout(); plt.savefig("eda_resolution_scatter.png", dpi=240); plt.close()
            print("✔ eda_resolution_scatter.png")

# 4) Heatmap alignment method bar (e.g., linear/time)
if halign is not None:
    method_col = None
    for c in halign.columns:
        if c.lower() in ("method","align_method","est_method"):
            method_col = c; break
    if method_col is None:
        # heuristic: small set of strings like {'linear','time'}
        for c in halign.columns:
            if halign[c].dtype == object and halign[c].nunique() <= 6:
                vals = set(str(x).lower() for x in halign[c].dropna().unique())
                if vals.issubset({"linear","time","none","na"}):
                    method_col = c; break
    if method_col is not None:
        counts = halign[method_col].astype(str).str.lower().value_counts()
        if len(counts) > 0:
            plt.figure(figsize=(6,4))
            plt.bar(counts.index.tolist(), counts.values.tolist())
            plt.xlabel("Alignment Method")
            plt.ylabel("Videos")
            plt.title("Heatmap Alignment Methods")
            plt.tight_layout(); plt.savefig("eda_heatmap_alignment_method_bar.png", dpi=220); plt.close()
            print("✔ eda_heatmap_alignment_method_bar.png")

# 5) Alignment offset histogram (absolute frames)
if halign is not None:
    cand = [c for c in halign.columns if any(k in c.lower() for k in ["offset","lag","shift"])]
    off = None
    for c in cand:
        v = pd.to_numeric(halign[c], errors="coerce")
        if v.notna().sum() >= 10 and v.abs().median() < 2000:
            off = v; break
    if off is not None:
        plt.figure(figsize=(8,5))
        plt.hist(off.dropna().abs(), bins=30)
        plt.xlabel("Absolute alignment offset (frames)")
        plt.ylabel("Videos")
        plt.title("Heatmap↔Video Alignment Offset")
        plt.tight_layout(); plt.savefig("eda_heatmap_alignment_offset_hist.png", dpi=220); plt.close()
        print("✔ eda_heatmap_alignment_offset_hist.png")

print("Done.")
