# make_eda_advanced.py
# Produce 4 useful EDA figures from videos + YOLO JSONs + (optional) heatmap videos.
# A) Track-length histogram (vehicles)
# B) Ego-band intrusions per video (count histogram)
# C) Flow vs IoU scatter near overlap events (separates parked FPs from moving collisions)
# D) Heat intensity inside ego-band over time for one example video (needs heatmaps)
#
# Notes:
# - Uses only OpenCV + matplotlib + numpy + json.
# - One chart per figure, matplotlib only, no custom colors.
# - Downscales frames to width 320 for speed.
# - Robust: skips missing files and continues.

import os, glob, json, math, random
from collections import defaultdict
import numpy as np
import cv2
import matplotlib.pyplot as plt

VIDEOS_DIR   = "data_raw/videos"
DETS_DIR     = "data/detections"
HEAT_DIR     = "data_raw/heatmaps"      # optional
OUT_DIR      = "eda_figs"

# Thresholds / params
SCALE_WIDTH  = 320           # downscale width for fast flow
IOU_VV       = 0.25          # vehicle-vehicle overlap threshold
IOU_VP       = 0.08          # vehicle-ped/bike overlap threshold
EGO_BAND_FRAC = 0.15         # bottom x% of frame = ego-band
MAX_SAMPLES_SCATTER = 2500   # cap points in the flow-vs-IoU scatter
FLOW_WIN     = 15            # Farnebäck window size

os.makedirs(OUT_DIR, exist_ok=True)

# ---------- utils ----------
def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1,bx1), max(ay1,by1)
    ix2, iy2 = min(ax2,bx2), min(ay2,by2)
    iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
    inter = iw*ih
    ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter/ua if ua>0 else 0.0

def bottom(b, H, frac):
    return (b[3] / max(H,1.0)) >= (1.0 - frac)

def load_json(path):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return []

def cap_open(path):
    cap = cv2.VideoCapture(path)
    return cap if cap.isOpened() else None

def read_gray(cap, frame_idx, scale_width=SCALE_WIDTH):
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_idx-1))
    ok, im = cap.read()
    if not ok: return None, None, 1.0
    h, w = im.shape[:2]
    if w > scale_width:
        s = scale_width / float(w)
        im = cv2.resize(im, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA)
    else:
        s = 1.0
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return g, (h, w), s

def flow_median_mag(cap, f0, f1, roi=None, scale_width=SCALE_WIDTH):
    g0, orig, s = read_gray(cap, f0, scale_width)
    if g0 is None: return None
    g1, _, _ = read_gray(cap, f1, scale_width)
    if g1 is None: return None
    if roi is not None:
        x1,y1,x2,y2 = [int(v*s) for v in roi]
        x1=max(0,x1); y1=max(0,y1); x2=min(g0.shape[1]-1, x2); y2=min(g0.shape[0]-1, y2)
        if x2<=x1 or y2<=y1: return 0.0
        g0 = g0[y1:y2, x1:x2]; g1 = g1[y1:y2, x1:x2]
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, FLOW_WIN, 3, 5, 1.1, 0)
    mag = np.sqrt(flow[...,0]**2 + flow[...,1]**2)
    return float(np.median(mag))

def save(fig_path):
    plt.tight_layout()
    plt.savefig(fig_path, dpi=240)
    plt.close()
    print("wrote", fig_path)

# ---------- gather video list ----------
vid_paths = {os.path.splitext(os.path.basename(p))[0]: p
             for p in glob.glob(os.path.join(VIDEOS_DIR, "*.mp4"))}

# ---------- A) track-length histogram (vehicles) ----------
track_lengths = []
for vid, vpath in vid_paths.items():
    det_path = os.path.join(DETS_DIR, f"{vid}.json")
    dets = load_json(det_path)
    # group by (category, track_id)
    per_track_frames = defaultdict(set)
    for d in dets:
        cat = d.get("category","")
        if cat != "vehicle": 
            # treat 'car','truck','bus' also as vehicle if present
            if cat in ("car","truck","bus"): cat = "vehicle"
            else: continue
        tid = d.get("track_id", -1)
        if tid == -1: 
            # fallback: group by bbox rounded to reduce noise if no tracking
            tid = ("box", int(d["bbox_xyxy"][0]//10), int(d["bbox_xyxy"][1]//10))
        per_track_frames[tid].add(int(d.get("frame", 0)))
    for tid, frs in per_track_frames.items():
        track_lengths.append(len(frs))

if track_lengths:
    plt.figure(figsize=(8,5))
    plt.hist(track_lengths, bins=30)
    plt.xlabel("Vehicle track length (frames)")
    plt.ylabel("Count")
    plt.title("Vehicle Track-Length Distribution")
    save(os.path.join(OUT_DIR, "A_track_length_hist.png"))

# ---------- B) ego-band intrusions per video ----------
intrusions_per_video = []
for vid, vpath in vid_paths.items():
    det_path = os.path.join(DETS_DIR, f"{vid}.json")
    dets = load_json(det_path)
    # need height; pull from first record if present, else read one frame
    H = None; W = None
    for d in dets:
        if "h" in d and "w" in d:
            H, W = int(d["h"]), int(d["w"]); break
    if H is None:
        cap = cap_open(vpath)
        if cap:
            H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            cap.release()
    if H is None: continue

    intrusions = 0
    by_frame = defaultdict(list)
    for d in dets:
        by_frame[int(d.get("frame",0))].append(d)
    for f, dd in by_frame.items():
        for d in dd:
            cat = d.get("category","")
            if cat in ("person","pedestrian","bicycle","bicyclist","motorcycle","vehicle","dog","cat","animal"):
                if bottom(d["bbox_xyxy"], H, EGO_BAND_FRAC):
                    intrusions += 1
                    break  # count once per frame
    intrusions_per_video.append(intrusions)

if intrusions_per_video:
    plt.figure(figsize=(8,5))
    plt.hist(intrusions_per_video, bins=30)
    plt.xlabel("Frames with ego-band intrusion (per video)")
    plt.ylabel("Videos")
    plt.title("Ego-Band Intrusions per Video")
    save(os.path.join(OUT_DIR, "B_ego_band_intrusions_hist.png"))

# ---------- C) Flow vs IoU scatter near overlap events ----------
# Sample across all videos; for a pair of overlapping boxes, compute IoU
# and median flow in their union region (frame-1->frame or frame->frame+1).
points = []
rng = random.Random(0)

for vid, vpath in vid_paths.items():
    det_path = os.path.join(DETS_DIR, f"{vid}.json")
    dets = load_json(det_path)
    if not dets: continue
    by_frame = defaultdict(list)
    for d in dets:
        by_frame[int(d.get("frame",0))].append(d)
    cap = cap_open(vpath)
    if not cap: continue
    F = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for f, dd in by_frame.items():
        # small random subsample of frames to limit runtime
        if rng.random() > 0.25: 
            continue
        # pairwise overlaps
        n = len(dd)
        for i in range(n):
            for j in range(i+1, n):
                di, dj = dd[i], dd[j]
                ci, cj = di.get("category",""), dj.get("category","")
                # normalize vehicle-like names
                if ci in ("car","truck","bus"): ci = "vehicle"
                if cj in ("car","truck","bus"): cj = "vehicle"
                thr = IOU_VV if (ci=="vehicle" and cj=="vehicle") else IOU_VP
                iou = iou_xyxy(di["bbox_xyxy"], dj["bbox_xyxy"])
                if iou < thr: 
                    continue
                # compute flow in union ROI around f
                x1 = min(di["bbox_xyxy"][0], dj["bbox_xyxy"][0])
                y1 = min(di["bbox_xyxy"][1], dj["bbox_xyxy"][1])
                x2 = max(di["bbox_xyxy"][2], dj["bbox_xyxy"][2])
                y2 = max(di["bbox_xyxy"][3], dj["bbox_xyxy"][3])
                fm0 = flow_median_mag(cap, max(1, f-1), f, roi=(x1,y1,x2,y2))
                fm1 = flow_median_mag(cap, f, min(F-1, f+1), roi=(x1,y1,x2,y2))
                if fm0 is None or fm1 is None:
                    continue
                flow_mag = max(fm0, fm1)
                points.append((iou, flow_mag))
                if len(points) >= MAX_SAMPLES_SCATTER:
                    break
            if len(points) >= MAX_SAMPLES_SCATTER:
                break
        if len(points) >= MAX_SAMPLES_SCATTER:
            break
    cap.release()
    if len(points) >= MAX_SAMPLES_SCATTER:
        break

if points:
    pts = np.array(points)
    plt.figure(figsize=(6,5))
    plt.scatter(pts[:,0], pts[:,1], s=8, alpha=0.6)
    plt.xlabel("IoU at overlap")
    plt.ylabel("Median optical-flow magnitude (px)")
    plt.title("Flow vs IoU near Overlaps")
    save(os.path.join(OUT_DIR, "C_flow_vs_iou_scatter.png"))

# ---------- D) Heat intensity in ego band over time (example) ----------
# Choose the first video that has a matching heatmap file.
heat_vid = None
for vid in vid_paths.keys():
    if os.path.exists(os.path.join(HEAT_DIR, f"{vid}.mp4")):
        heat_vid = vid
        break

if heat_vid is not None:
    vpath = vid_paths[heat_vid]
    hpath = os.path.join(HEAT_DIR, f"{heat_vid}.mp4")
    vcap = cap_open(vpath); hcap = cap_open(hpath)
    if vcap and hcap:
        H = int(vcap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        W = int(vcap.get(cv2.CAP_PROP_FRAME_WIDTH))
        F = int(min(vcap.get(cv2.CAP_PROP_FRAME_COUNT), hcap.get(cv2.CAP_PROP_FRAME_COUNT)))
        band_y = int((1.0 - EGO_BAND_FRAC) * H)

        means = []
        for f in range(F):
            okv, frame = vcap.read()
            okh, heat = hcap.read()
            if not okv or not okh:
                break
            # assume heatmaps already look like bright attention; convert to gray
            hg = cv2.cvtColor(heat, cv2.COLOR_BGR2GRAY)
            egoband = hg[band_y:H, :]
            means.append(float(np.mean(egoband)))

        vcap.release(); hcap.release()
        if means:
            plt.figure(figsize=(9,4))
            plt.plot(np.arange(len(means)), means)
            plt.xlabel("Frame")
            plt.ylabel("Mean heat (ego-band)")
            plt.title(f"Heat in Ego-Band Over Time — example video {heat_vid}")
            save(os.path.join(OUT_DIR, "D_heat_in_egoband_example.png"))
    else:
        if vcap: vcap.release()
        if hcap: hcap.release()
