# src/pseudo/make_pseudo_labels_v5.py
import os, json, argparse, math, sys
import numpy as np, pandas as pd, cv2

# Optional YOLO (only if --use_yolo)
try:
    from ultralytics import YOLO  # pip install ultralytics
    _HAS_YOLO = True
except Exception:
    _HAS_YOLO = False

VEH, PED, BIKE, ANIM = "vehicle", "pedestrian", "bicycle", "animal"
OBST = "obstacle"  # new canonical for unknown moving masses (rockslide/debris/etc.)

COCO_TO_CANON = {
    "person": PED,
    "bicycle": BIKE,
    "motorcycle": BIKE,
    "car": VEH,
    "bus": VEH,
    "truck": VEH,
    "train": VEH,
    "boat": VEH,  # rare; treat as vehicle if appears
    "dog": ANIM, "cat": ANIM, "horse": ANIM, "cow": ANIM, "sheep": ANIM, "bird": ANIM,
    # extend as needed
}

ANIMAL_NAMES = {"dog","cat","horse","cow","sheep","bird","animal"}
VEH_NAMES    = {"car","bus","truck","train","motorcycle","bicycle","vehicle","boat"}
PERSON_NAME  = {"person"}

# ---------- geometry / utils ----------
def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter / ua if ua > 0 else 0.0

def area(b): x1, y1, x2, y2 = b; return max(0, x2 - x1) * max(0, y2 - y1)
def center(b): x1, y1, x2, y2 = b; return (0.5*(x1+x2), 0.5*(y1+y2))
def bottom(b, H, frac): return (b[3] / max(H, 1.0)) >= (1.0 - frac)

def read_frame(cap, idx, scaleW=320):
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(idx) - 1))
    ok, im = cap.read()
    if not ok: return None, 1.0
    h, w = im.shape[:2]
    if w > scaleW:
        s = scaleW / float(w)
        im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    else:
        s = 1.0
    return im, s

def median_flow_mag(cap, f0, f1, roi=None, scaleW=320):
    """Return median optical-flow magnitude between frames f0->f1 (1-based frame idx)."""
    im0, s0 = read_frame(cap, f0, scaleW); im1, s1 = read_frame(cap, f1, scaleW)
    if im0 is None or im1 is None: return 0.0
    g0 = cv2.cvtColor(im0, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)
    if roi is not None:
        x1, y1, x2, y2 = [int(v * s0) for v in roi]
        x1 = max(0, x1); y1 = max(0, y1); x2 = min(g0.shape[1] - 1, x2); y2 = min(g0.shape[0] - 1, y2)
        if x2 <= x1 or y2 <= y1: return 0.0
        g0 = g0[y1:y2, x1:x2]; g1 = g1[y1:y2, x1:x2]
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.1, 0)
    mag = np.sqrt(flow[...,0]**2 + flow[...,1]**2)
    return float(np.median(mag))

def fullframe_flow_mag(cap, f0, f1, scaleW=320):
    """Return full-frame optical-flow magnitude map (float32) for obstacle blobs."""
    im0, s0 = read_frame(cap, f0, scaleW); im1, s1 = read_frame(cap, f1, scaleW)
    if im0 is None or im1 is None: return None, 1.0
    g0 = cv2.cvtColor(im0, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.1, 0)
    mag = np.sqrt(flow[...,0]**2 + flow[...,1]**2).astype(np.float32)
    return mag, s0

def track_center_speed(curr_box, prev_box):
    cx1, cy1 = center(prev_box); cx2, cy2 = center(curr_box)
    return math.hypot(cx2-cx1, cy2-cy1)

def in_road_roi(b, W, H):
    # Simple trapezoid-ish proxy: accept bottom 60% of image
    x1,y1,x2,y2 = b
    cy = 0.5*(y1+y2)
    return cy >= 0.4*H

def shrink_box(b, frac):
    # shrink on all sides by fraction of (width/height)
    x1,y1,x2,y2 = map(float, b)
    w = max(1.0, x2-x1); h = max(1.0, y2-y1)
    dx = frac * w; dy = frac * h
    nx1 = x1 + dx; ny1 = y1 + dy
    nx2 = x2 - dx; ny2 = y2 - dy
    if nx2 <= nx1 or ny2 <= ny1:
        return (x1,y1,x2,y2)  # fallback if over-shrunk
    return (nx1, ny1, nx2, ny2)

def diag_norm(W,H):
    return math.hypot(W, H)

def box_center(b):
    x1,y1,x2,y2 = map(float, b); return (0.5*(x1+x2), 0.5*(y1+y2))

def find_prev_same_track(d_now, prev_dets):
    tid = d_now.get("track_id", -1)
    if tid == -1:
        return None
    for d in prev_dets:
        if d.get("track_id", -1) == tid:
            return d
    return None

def closing_speed(di_now, di_prev, dj_now, dj_prev, img_diag):
    """
    Positive if boxes are approaching (based on relative pos/vel). Normalized by image diagonal.
    """
    if di_prev is None or dj_prev is None:
        return 0.0
    ci_now = box_center(di_now["bbox_xyxy"]); ci_prev = box_center(di_prev["bbox_xyxy"])
    cj_now = box_center(dj_now["bbox_xyxy"]); cj_prev = box_center(dj_prev["bbox_xyxy"])
    vi = (ci_now[0]-ci_prev[0], ci_now[1]-ci_prev[1])
    vj = (cj_now[0]-cj_prev[0], cj_now[1]-cj_prev[1])
    r  = (cj_now[0]-ci_now[0], cj_now[1]-ci_now[1])   # i -> j
    vr = (vj[0]-vi[0], vj[1]-vi[1])                   # rel vel (j-i)
    dot = r[0]*vr[0] + r[1]*vr[1]
    speed = math.hypot(vr[0], vr[1]) / max(img_diag, 1.0)
    return speed if dot < 0 else 0.0  # only count approaching

def is_both_parked_window(byf, f, k, speed_eps, img_diag, detA, detB):
    """
    Check ~k-frame window around f: if both tracks are slow most of the time → treat as parked adjacency.
    Requires track_id for both.
    """
    tidA = detA.get("track_id", -1); tidB = detB.get("track_id", -1)
    if tidA == -1 or tidB == -1:
        return False  # can't assess reliably without IDs
    lo, hi = max(1, f - k//2), f + k//2
    slowA = slowB = 0
    for ff in range(lo+1, hi+1):
        prev = byf.get(ff-1, []); cur = byf.get(ff, [])
        pA = next((d for d in prev if d.get("track_id",-1)==tidA), None)
        cA = next((d for d in cur  if d.get("track_id",-1)==tidA), None)
        pB = next((d for d in prev if d.get("track_id",-1)==tidB), None)
        cB = next((d for d in cur  if d.get("track_id",-1)==tidB), None)
        if pA and cA:
            vA = math.hypot(*(np.subtract(box_center(cA["bbox_xyxy"]), box_center(pA["bbox_xyxy"])))) / max(img_diag,1.0)
            if vA <= speed_eps: slowA += 1
        if pB and cB:
            vB = math.hypot(*(np.subtract(box_center(cB["bbox_xyxy"]), box_center(pB["bbox_xyxy"])))) / max(img_diag,1.0)
            if vB <= speed_eps: slowB += 1
    need = max(1, (hi - lo) // 2)
    return (slowA >= need) and (slowB >= need)

# ---------- obstacle helpers (motion blobs) ----------
def merge_boxes(boxes, thr=0.3):
    merged = []
    for b in boxes:
        placed=False
        for i, mb in enumerate(merged):
            if iou_xyxy(b, mb) >= thr:
                x1=min(b[0],mb[0]); y1=min(b[1],mb[1]); x2=max(b[2],mb[2]); y2=max(b[3],mb[3])
                merged[i]=(x1,y1,x2,y2)
                placed=True; break
        if not placed:
            merged.append(b)
    return merged

def obstacle_blobs_from_flow(flow_mag, W, H, tau, min_area_frac, dilate_k=3):
    # threshold flow to binary mask
    m = (flow_mag >= tau).astype(np.uint8)*255
    if dilate_k>0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(dilate_k,dilate_k))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    cnts,_ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes=[]
    min_area = min_area_frac * (W*H)
    for c in cnts:
        x,y,w,h = cv2.boundingRect(c)
        if w*h >= min_area:
            boxes.append((float(x),float(y),float(x+w),float(y+h)))
    return merge_boxes(boxes, thr=0.3)

# ---------- detection io ----------
def load_dets_json(path):
    with open(path) as f: data = json.load(f)
    byf = {}
    for d in data:
        byf.setdefault(int(d["frame"]), []).append(d)
    return byf, data

# ---------- simple IOU tracker (also used for YOLO; we can re-use another instance for obstacles) ----------
class IOUTracker:
    def __init__(self, iou_thr=0.3):
        self.iou_thr = iou_thr
        self._next_id = 1
        self._prev = []  # list of dicts: {id, box, cls, conf}
    def update(self, dets):
        # dets: list of (box, cls_name, conf)
        assigned = set()
        out = []
        # match prev->curr by greedy IoU
        for p in self._prev:
            best_idx, best_iou = -1, 0.0
            for i,(b,cls,conf) in enumerate(dets):
                if i in assigned: continue
                if cls != p["cls"]: continue
                iou = iou_xyxy(b, p["box"])
                if iou > best_iou:
                    best_iou, best_idx = iou, i
            if best_idx != -1 and best_iou >= self.iou_thr:
                b, cls, conf = dets[best_idx]
                assigned.add(best_idx)
                out.append({"track_id": p["id"], "bbox_xyxy": b, "category": cls, "conf": conf})
            # else: dropped

        # new tracks
        for i,(b,cls,conf) in enumerate(dets):
            if i in assigned: continue
            tid = self._next_id; self._next_id += 1
            out.append({"track_id": tid, "bbox_xyxy": b, "category": cls, "conf": conf})

        # save for next
        self._prev = [{"id": o["track_id"], "box": o["bbox_xyxy"], "cls": o["category"], "conf": o["conf"]} for o in out]
        return out

# ---------- YOLO wrapper ----------
class YoloRunner:
    def __init__(self, weights="yolov8n.pt", conf=0.25, device=None, classes=None):
        if not _HAS_YOLO:
            raise RuntimeError("ultralytics not installed. Run `pip install ultralytics` or disable --use_yolo.")
        self.model = YOLO(weights)
        self.conf = conf
        self.device = device
        self.classes = classes  # optional filter

    def detect_frame(self, img_bgr):
        # returns list of (box_xyxy, cls_name, conf)
        res = self.model.predict(img_bgr, conf=self.conf, device=self.device, verbose=False)[0]
        outs = []
        for b, c, s in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int), res.boxes.conf.cpu().numpy()):
            cls_name = self.model.names[c]
            if (self.classes is not None) and (cls_name not in self.classes):
                continue
            # canonicalize
            canon = COCO_TO_CANON.get(cls_name, None)
            if canon is None:
                continue
            outs.append((tuple(map(float, b)), canon, float(s)))
        return outs

# ---------- heatmap helpers ----------
def _open_heatcap(row):
    p = row.get("heatmap_path", None)
    if not isinstance(p, str) or not os.path.exists(p): return None
    cap = cv2.VideoCapture(p)
    if not cap or not cap.isOpened(): return None
    return cap

def _map_vid_to_heat(f_vid, fps_vid, frames_vid, row):
    method = row.get("method", "linear")
    scale  = float(row.get("scale", 1.0))
    off    = int(row.get("offset_h_frames", 0))
    fps_h  = float(row.get("fps_heat", 0.0))
    frames_h = int(row.get("frames_heat", 0))
    if method == "time" and fps_vid and fps_h:
        t = float(f_vid) / float(fps_vid)
        ih = int(round(t * fps_h + off))
    else:
        ih = int(round(f_vid * scale + off))
    ih = max(1, ih)
    if frames_h > 0:
        ih = min(frames_h, ih)
    return ih

def _read_heat_frame(cap, idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(idx)-1))
    ok, im = cap.read()
    if not ok: return None
    if im.ndim == 3:
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    else:
        gray = im
    return (gray.astype(np.float32) / 255.0).clip(0.0, 1.0)

def _roi_mean(arr, box):
    h, w = arr.shape[:2]
    x1,y1,x2,y2 = [int(v) for v in box]
    x1 = max(0,x1); y1 = max(0,y1); x2 = min(w-1,x2); y2 = min(h-1,y2)
    if x2<=x1 or y2<=y1: return float(arr.mean())
    roi = arr[y1:y2, x1:x2]
    return float(roi.mean()) if roi.size>0 else float(arr.mean())

# ---------- hazard helper ----------
def near_miss(byf, H, W, bottom_frac=0.15):
    for f in sorted(byf.keys()):
        for d in byf[f]:
            if d["category"] in (PED, BIKE, VEH, ANIM):
                b = d["bbox_xyxy"]
                if bottom(b, H, bottom_frac) or area(b) >= 0.20 * W * H:
                    return True, f
    return False, -1

# ---------- count helpers ----------
def build_prev_index(prev_dets):
    by_tid = {}
    for d in prev_dets:
        tid = d.get("track_id", -1)
        if tid != -1:
            by_tid[tid] = d
    return by_tid

def is_rider(person_box, cycle_boxes, iou_thr):
    for cb in cycle_boxes:
        if iou_xyxy(person_box, cb) >= iou_thr:
            return True
    return False

def bbox_mean_flow(cap, f, F, box, flow_glob_tau=None):
    if cap is None:
        return 0.0, 0.0
    x1,y1,x2,y2 = map(int, box)
    fr0, fr1 = max(1, f-1), f
    fr2 = min(F, f+1)
    roi = (x1,y1,x2,y2)
    loc = max(
        median_flow_mag(cap, fr0, fr1, roi=roi),
        median_flow_mag(cap, fr1, fr2, roi=roi),
    )
    glob = max(
        median_flow_mag(cap, fr0, fr1, roi=None),
        median_flow_mag(cap, fr1, fr2, roi=None),
    )
    return loc, glob

def compute_counts(byf, start_f, F, args, W, H, cap=None):
    if start_f is None or start_f <= 0:
        return 0,0,0,0, {"persons":set(),"cycles":set(),"animals":set(),"vehicles":set()}
    win = args.count_win_crash if args.count_win_crash>0 else 30
    lo, hi = max(1, start_f-win), min(F, start_f+win)
    seen = {}  # tid -> dict(class, first, last, moving, road)
    cycles_by_f = {}

    for f in range(lo, hi+1):
        dets = byf.get(f, [])
        cboxes = [d["bbox_xyxy"] for d in dets if d["category"] in (BIKE,)]
        cycles_by_f[f] = cboxes
        prev_map = build_prev_index(byf.get(f-1, []))
        for d in dets:
            tid = d.get("track_id", -1)
            if tid == -1:
                continue
            cls = d["category"]
            box = d["bbox_xyxy"]
            in_road = in_road_roi(box, W, H)
            loc, glob = bbox_mean_flow(cap, f, F, box)
            mv = loc
            if tid in prev_map:
                mv = max(mv, track_center_speed(box, prev_map[tid]["bbox_xyxy"]))
            moving = (loc >= args.flow_bbox_tau) or (mv >= args.parked_speed_eps) or (glob >= args.flow_global)
            rec = seen.get(tid, {"class":cls, "first":f, "last":f, "moving":False, "road":False})
            rec["class"] = cls
            rec["last"]  = f
            rec["moving"]= rec["moving"] or bool(moving)
            rec["road"]  = rec["road"]  or bool(in_road)
            seen[tid] = rec

    ped_ids, rider_ids, anim_ids, veh_ids = set(), set(), set(), set()
    info = {"persons":set(),"cycles":set(),"animals":set(),"vehicles":set()}

    for f in range(lo, hi+1):
        dets = byf.get(f, [])
        cboxes = cycles_by_f[f]
        for d in dets:
            tid = d.get("track_id", -1)
            if tid == -1 or tid not in seen:
                continue
            rec = seen[tid]
            persist = (rec["last"] - rec["first"] + 1) >= args.min_persist
            if not persist or not rec["road"]:
                continue
            cls = rec["class"]
            box = d["bbox_xyxy"]

            if cls == PED:
                if is_rider(box, cboxes, args.rider_iou):
                    rider_ids.add(tid); info["cycles"].add(tid)
                else:
                    ped_ids.add(tid); info["persons"].add(tid)
            elif cls == ANIM:
                anim_ids.add(tid); info["animals"].add(tid)
            elif cls == VEH:
                if not rec["moving"]:  # parked filter
                    continue
                veh_ids.add(tid); info["vehicles"].add(tid)

    nb = len(rider_ids)
    na = len(anim_ids)
    npd = len(ped_ids)
    nv = len(veh_ids)
    return nb, na, npd, nv, info

def normalize_row(row):
    if "no crash" in str(row["Crash Severity"]).strip().lower():
        row["Incident Detection"] = 0
        row["Ego-car involved"]   = 0
    if row["Incident Detection"] in (0, "0", 0.0):
        row["Crash Severity"] = "0. No Crash"

    for k in ["Number of Bicyclists/Scooters","Number of animals involved",
              "Number of pedestrians involved","Number of vehicles involved (excluding ego-car)"]:
        try:
            row[k] = int(max(0, round(float(row.get(k, 0) or 0))))
        except Exception:
            row[k] = 0

    try:
        row["Incident window start frame"] = int(max(1, round(float(row.get("Incident window start frame", 1)))))
    except Exception:
        row["Incident window start frame"] = 1

    if row.get("Incident Detection", 0) == 1 and not str(row.get("Incident Recognition","")).strip():
        row["Incident Recognition"] = "unknown"
    if (row.get("Incident Recognition") not in ("", None, "unknown")) and not str(row.get("Caption Before Incident","")).strip():
        row["Caption Before Incident"] = "Ego-car is driving; scene elements appear ahead."
    return row

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="data/metadata.csv")
    ap.add_argument("--det_dir", default="data/detections", help="used if --use_yolo is NOT set")
    ap.add_argument("--videos_dir", default="data_raw/videos")
    ap.add_argument("--align_csv", default="data/heatmap_align.csv")
    ap.add_argument("--out", default="data/labels_train.csv")

    # accident logic thresholds
    ap.add_argument("--veh_iou", type=float, default=0.25)
    ap.add_argument("--vp_iou",  type=float, default=0.08)
    ap.add_argument("--bottom_frac", type=float, default=0.15)
    ap.add_argument("--flow_roi", type=float, default=0.22)
    ap.add_argument("--flow_global", type=float, default=0.07)
    ap.add_argument("--rel_speed", type=float, default=0.012)
    ap.add_argument("--area_grow", type=float, default=0.08)
    ap.add_argument("--support_frames", type=int, default=2)

    # heat usage (soft, never a hard gate)
    ap.add_argument("--use_heat", action="store_true")
    ap.add_argument("--heat_gate_acc", type=float, default=0.18)
    ap.add_argument("--heat_gate_haz", type=float, default=0.15)
    ap.add_argument("--heat_refine_win", type=int, default=10)
    ap.add_argument("--heat_weight", type=float, default=0.25)

    # counting & filters
    ap.add_argument("--count_win_crash", type=int, default=30, help="±frames around crash start")
    ap.add_argument("--count_win_haz",   type=int, default=60, help="±frames around hazard start")
    ap.add_argument("--min_persist",     type=int, default=6,  help="frames a track must persist")
    ap.add_argument("--rider_iou",       type=float, default=0.25, help="IoU(person, cycle) to classify rider")
    ap.add_argument("--flow_bbox_tau",   type=float, default=0.8, help="bbox flow to accept as moving")

    # run control
    ap.add_argument("--ids", type=str, default="", help="comma-separated video ids")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--no_flow", action="store_true")

    # YOLO options
    ap.add_argument("--use_yolo", action="store_true")
    ap.add_argument("--yolo_weights", type=str, default="yolov8n.pt")
    ap.add_argument("--yolo_conf", type=float, default=0.25)
    ap.add_argument("--yolo_device", type=str, default=None)

    # --- tighten boxes + approach-motion + parked filter ---
    ap.add_argument("--bbox_shrink", type=float, default=0.08, help="shrink each box by this fraction before IoU collision check")
    ap.add_argument("--min_pair_close_speed", type=float, default=0.006, help="min closing speed (diag-normalized) to count as collision")
    ap.add_argument("--parked_k", type=int, default=10, help="frames window to evaluate parked adjacency")
    ap.add_argument("--parked_speed_eps", type=float, default=0.003, help="diag-normalized speed threshold for 'parked'")

    # --- obstacle (motion-blob) detection ---
    ap.add_argument("--use_obstacle", action="store_true", help="enable motion-blob obstacle pseudo-detections")
    ap.add_argument("--obst_flow_tau", type=float, default=1.2, help="flow magnitude threshold to seed obstacle blobs (scaled to your flow)")
    ap.add_argument("--obst_min_area", type=float, default=0.01, help="min obstacle area as fraction of frame (e.g., 1%)")
    ap.add_argument("--obst_dilate", type=int, default=3, help="morph close/dilate size for obstacle mask")
    ap.add_argument("--obst_iou_merge", type=float, default=0.3, help="merge threshold for obstacle blobs per frame")

    args = ap.parse_args()

    meta = pd.read_csv(args.metadata)
    align = pd.read_csv(args.align_csv) if (args.use_heat and os.path.exists(args.align_csv)) else pd.DataFrame()
    A = align.set_index("video").to_dict(orient="index") if not align.empty else {}

    idset = set(s.strip() for s in args.ids.split(",") if s.strip()) if args.ids else None
    if idset:
        meta = meta[meta["video"].astype(str).isin(idset)].reset_index(drop=True)
    if args.limit and len(meta) > args.limit:
        meta = meta.iloc[:args.limit].copy()

    # YOLO + tracker init (optional)
    yolo = None
    tracker = None
    if args.use_yolo:
        if not _HAS_YOLO:
            print("ERROR: --use_yolo set but ultralytics not installed.", file=sys.stderr)
            sys.exit(1)
        yolo = YoloRunner(weights=args.yolo_weights, conf=args.yolo_conf, device=args.yolo_device)
        tracker = IOUTracker(iou_thr=0.3)

    # obstacle tracker (separate, so it doesn't interfere with YOLO ids)
    obst_tracker = IOUTracker(iou_thr=args.obst_iou_merge) if args.use_obstacle else None

    total = len(meta)
    rows = []

    for idx, r in enumerate(meta.itertuples(index=False), start=1):
        vid = str(getattr(r, "video"))
        H = int(getattr(r, "height", 720)); W = int(getattr(r, "width", 1280))
        F = int(getattr(r, "frames", 0)); fps_v = float(getattr(r, "fps", 25.0))
        detp = os.path.join(args.det_dir, f"{vid}.json")
        vpath = os.path.join(args.videos_dir, f"{vid}.mp4")
        if args.verbose:
            print(f"[{idx}/{total}] video {vid}")

        # defaults
        inc = -1; ego = 0; rec = "unknown"; sev = "0. No Crash"; start = max(1, F // 2)
        nb = na = npd = nv = 0
        before = "Ego-car is driving on a normal road with no issues visible."
        reason = "No incident occurs."
        plw = 0.6

        # heat setup
        hcap = None; hrow = None
        if args.use_heat and vid in A:
            hrow = A[vid]
            hcap = _open_heatcap(hrow)

        def heat_score_at(fidx, union_roi=None):
            if not hcap or not hrow: return 0.0
            ih = _map_vid_to_heat(fidx, fps_v, F, hrow)
            h = _read_heat_frame(hcap, ih)
            if h is None: return 0.0
            if union_roi is None:
                return float(h.mean())
            return float(0.5*h.mean() + 0.5*_roi_mean(h, union_roi))

        # build detections by frame
        byf = {}
        if args.use_yolo:
            cap_full = cv2.VideoCapture(vpath)
            if not cap_full or not cap_full.isOpened():
                print(f"WARNING: cannot open video {vpath}, skipping YOLO; trying JSON", file=sys.stderr)
                args.use_yolo = False  # fallback
            else:
                fidx = 1
                while True:
                    ok, frame = cap_full.read()
                    if not ok: break
                    dets = yolo.detect_frame(frame)  # list of (box, canon_cls, conf)
                    trk = tracker.update(dets)      # adds track_id
                    # adapt to our schema
                    frame_list = []
                    for t in trk:
                        frame_list.append({
                            "frame": fidx,
                            "bbox_xyxy": tuple(map(float, t["bbox_xyxy"])) ,
                            "category": t["category"],
                            "conf": float(t["conf"]),
                            "track_id": int(t["track_id"]),
                        })
                    byf[fidx] = frame_list
                    fidx += 1
                cap_full.release()

        if not args.use_yolo:
            if os.path.exists(detp):
                byf, _ = load_dets_json(detp)
            else:
                byf = {}

        # Begin core accident/hazard logic
        cap = cv2.VideoCapture(vpath) if (not args.no_flow and os.path.exists(vpath)) else None
        accident=False; cats=set(); trig_f=None; max_iou=0.0; pair_conf=0.0; support=0; multi_pairs=set()
        roi_heat_at_trig = 0.0

        try:
            frames_sorted = sorted(byf.keys())
            for f in frames_sorted:
                dets = list(byf.get(f, []))  # copy (we may extend with obstacles)
                prev_dets = byf.get(f-1, [])
                next_dets = byf.get(f+1, [])

                # ----- obstacle pseudo-dets from flow (optional) -----
                if args.use_obstacle and cap is not None:
                    # full-frame flow mag between f-1 -> f
                    flow_mag, s = fullframe_flow_mag(cap, max(1, f-1), f, scaleW=320)
                    if flow_mag is not None:
                        # map flow boxes from scaled space back to original frame space
                        # Note: read_frame uses scale factor s; so coordinates here are already in scaled frame.
                        # We can rescale the resulting boxes by 1/s to original frame width/height.
                        ob_boxes_scaled = obstacle_blobs_from_flow(flow_mag, flow_mag.shape[1], flow_mag.shape[0],
                                                                   args.obst_flow_tau, args.obst_min_area, dilate_k=args.obst_dilate)
                        ob_boxes = []
                        invs = 1.0 / max(s, 1e-6)
                        for (x1,y1,x2,y2) in ob_boxes_scaled:
                            ob_boxes.append((x1*invs, y1*invs, x2*invs, y2*invs))

                        # discard obstacle boxes mostly overlapping known YOLO boxes
                        known_boxes = [d["bbox_xyxy"] for d in dets]
                        filt_ob = []
                        for b in ob_boxes:
                            if all(iou_xyxy(b, kb) < 0.3 for kb in known_boxes):
                                filt_ob.append(b)

                        if filt_ob and obst_tracker is not None:
                            trk_in = [(b, OBST, 0.99) for b in filt_ob]  # high conf; motion-based
                            trk_out = obst_tracker.update(trk_in)
                            obst_dets = []
                            for t in trk_out:
                                obst_dets.append({
                                    "frame": f,
                                    "bbox_xyxy": tuple(map(float, t["bbox_xyxy"])),
                                    "category": OBST,
                                    "conf": float(t["conf"]),
                                    "track_id": int(t["track_id"]),
                                })
                            dets.extend(obst_dets)

                # ensure byf holds our extended dets (so next uses see them)
                byf[f] = dets

                # ----- pairwise collision scan -----
                hit=False
                for i in range(len(dets)):
                    for j in range(i+1, len(dets)):
                        di, dj = dets[i], dets[j]
                        ci, cj = di["category"], dj["category"]

                        # skip non-canonical things if ever present
                        if ci not in (VEH,PED,BIKE,ANIM,OBST) or cj not in (VEH,PED,BIKE,ANIM,OBST):
                            continue

                        # threshold by pair type
                        if (ci==VEH and cj==VEH):
                            thr = args.veh_iou
                        elif (ci==OBST or cj==OBST):
                            thr = max(0.06, args.vp_iou * 0.8)  # obstacles amorphous; allow looser overlap
                        else:
                            thr = args.vp_iou

                        # tighter boxes for IoU
                        bi_sh = shrink_box(di["bbox_xyxy"], args.bbox_shrink)
                        bj_sh = shrink_box(dj["bbox_xyxy"], args.bbox_shrink)
                        iou_now = iou_xyxy(bi_sh, bj_sh)
                        if iou_now < thr:
                            continue

                        # motion gate (Farnebäck)
                        motion_ok = True; flow_roi = 0.0; flow_glob=0.0
                        x1 = min(di["bbox_xyxy"][0], dj["bbox_xyxy"][0]); y1 = min(di["bbox_xyxy"][1], dj["bbox_xyxy"][1])
                        x2 = max(di["bbox_xyxy"][2], dj["bbox_xyxy"][2]); y2 = max(di["bbox_xyxy"][3], dj["bbox_xyxy"][3])
                        union_roi = (x1,y1,x2,y2)
                        if cap is not None:
                            flow_roi = max(
                                median_flow_mag(cap, max(1, f-1), f, roi=union_roi),
                                median_flow_mag(cap, f, min(F, f+1), roi=union_roi),
                            )
                            flow_glob = max(
                                median_flow_mag(cap, max(1, f-1), f, roi=None),
                                median_flow_mag(cap, f, min(F, f+1), roi=None),
                            )
                            motion_ok = (flow_roi >= args.flow_roi) or (flow_glob >= args.flow_roi*0.8)
                        if not motion_ok: 
                            continue

                        # relative motion or area growth
                        img_diag = diag_norm(W, H)
                        rel_ok = grow_ok = False

                        def _find_prev_match(d_now, prev_dets, want_cat):
                            tid = d_now.get("track_id", -1)
                            cand = [d for d in prev_dets if d["category"] == want_cat]
                            if tid != -1:
                                for d in cand:
                                    if d.get("track_id", -1) == tid:
                                        return d
                            # fallback IoU
                            best, best_i = None, 0.0
                            for d in cand:
                                ii = iou_xyxy(d_now["bbox_xyxy"], d["bbox_xyxy"])
                                if ii > best_i: best_i, best = ii, d
                            return best

                        dpi = _find_prev_match(di, prev_dets, ci)
                        dpj = _find_prev_match(dj, prev_dets, cj)
                        if dpi is not None and dpj is not None:
                            c_now_i, c_prev_i = center(di["bbox_xyxy"]), center(dpi["bbox_xyxy"])
                            c_now_j, c_prev_j = center(dj["bbox_xyxy"]), center(dpj["bbox_xyxy"])
                            mv_i = math.hypot(c_now_i[0]-c_prev_i[0], c_now_i[1]-c_prev_i[1]) / max(img_diag,1.0)
                            mv_j = math.hypot(c_now_j[0]-c_prev_j[0], c_now_j[1]-c_prev_j[1]) / max(img_diag,1.0)
                            rel_ok = (mv_i >= args.rel_speed) or (mv_j >= args.rel_speed)
                            a_prev = area(dpi["bbox_xyxy"]) + area(dpj["bbox_xyxy"])
                            a_now  = area(di["bbox_xyxy"])  + area(dj["bbox_xyxy"])
                            grow_ok = (a_prev > 0) and ((a_now - a_prev)/a_prev >= args.area_grow)

                        # approaching-motion requirement (or strong growth)
                        close_spd = closing_speed(di, dpi, dj, dpj, img_diag)
                        if (close_spd < args.min_pair_close_speed) and (not grow_ok) and (not rel_ok):
                            continue

                        # parked adjacency suppression
                        if is_both_parked_window(byf, f, args.parked_k, args.parked_speed_eps, img_diag, di, dj):
                            continue

                        # soft heat check
                        if args.use_heat:
                            hs = heat_score_at(f, union_roi=union_roi)
                            roi_heat_at_trig = hs
                            if hs < args.heat_gate_acc and flow_roi < (args.flow_roi * 1.1):
                                continue

                        # accept candidate accident
                        accident=True; trig_f=f; cats={ci,cj}
                        ego = int(bottom(shrink_box(di["bbox_xyxy"], args.bbox_shrink), H, args.bottom_frac) or
                                  bottom(shrink_box(dj["bbox_xyxy"], args.bbox_shrink), H, args.bottom_frac))
                        max_iou = max(max_iou, iou_now)
                        pair_conf = max(pair_conf, 0.5*di.get("conf",0.5)+0.5*dj.get("conf",0.5))
                        hit=True; break
                    if hit: break
                if accident: break

            # support, multi-pair, parked-lot filter
            if accident and trig_f is not None:
                lo, hi = max(1, trig_f-3), min(F, trig_f+3)
                for ff in range(lo, hi+1):
                    dets = byf.get(ff, [])
                    for i in range(len(dets)):
                        for j in range(i+1, len(dets)):
                            di, dj = dets[i], dets[j]
                            ci, cj = di["category"], dj["category"]
                            if (ci==VEH and cj==VEH):
                                thr = args.veh_iou
                            elif (ci==OBST or cj==OBST):
                                thr = max(0.06, args.vp_iou * 0.8)
                            else:
                                thr = args.vp_iou
                            if iou_xyxy(di["bbox_xyxy"], dj["bbox_xyxy"]) >= thr:
                                support += 1
                                if ci==VEH and cj==VEH:
                                    ti, tj = di.get("track_id",-1), dj.get("track_id",-1)
                                    if ti!=-1 and tj!=-1:
                                        multi_pairs.add(tuple(sorted((ti,tj))))

                if cap is not None:
                    gflow = max(
                        median_flow_mag(cap, max(1, trig_f-1), trig_f, roi=None),
                        median_flow_mag(cap, trig_f, min(F, trig_f+1), roi=None),
                    )
                    # crowd + low global motion + low heat + weak support → not accident
                    if gflow < args.flow_global and support < (args.support_frames+1) and (not args.use_heat or roi_heat_at_trig < args.heat_gate_acc):
                        accident=False

                if support < args.support_frames:
                    accident=False
                else:
                    start = trig_f

            # refine start to local heat peak before trigger (if available)
            if accident and args.use_heat and hcap and trig_f is not None:
                lo = max(1, trig_f - args.heat_refine_win); hi = trig_f
                best_f, best_s = trig_f, -1.0
                for ff in range(lo, hi+1):
                    s = heat_score_at(ff)
                    if s > best_s: best_s, best_f = s, ff
                start = int(best_f)

            # Not accident → hazard with heat help
            if not accident:
                hazard, hf = near_miss(byf, H, W, bottom_frac=args.bottom_frac)
                if hazard:
                    if args.use_heat and hcap:
                        lo = max(1, hf - 6); hi = min(F, hf + 2)
                        cand = [(ff, heat_score_at(ff)) for ff in range(lo, hi+1)]
                        hf = max(cand, key=lambda t:t[1])[0] if cand else hf
                    inc = 0; start = hf; ego = 1

                    # windowed counts for hazard
                    save_win = args.count_win_crash
                    try:
                        args.count_win_crash = args.count_win_haz
                        nb, na, npd, nv, info = compute_counts(byf, start, F, args, W, H, cap=None)
                    finally:
                        args.count_win_crash = save_win

                    # recognition from counts (stable)
                    if npd > 0:   rec = "pedestrian on the road"
                    elif nb > 0:  rec = "bicycle on road"
                    elif na > 0:  rec = "animal on the road"
                    elif nv > 0:  rec = "vehicle ahead"
                    else:         rec = "unknown"

                    before = "Ego-car is driving when traffic and objects appear closer ahead."
                    reason = "A road user moves into the ego lane area causing a hazardous situation."
                    plw = 0.65 + (0.10 if args.use_heat else 0.0)
                else:
                    inc = -1; plw = 0.6

            # finalize accident mapping / severity / confidence
            if accident:
                inc = 1
                nb, na, npd, nv, info = compute_counts(byf, start, F, args, W, H, cap=None)

                before = "Ego-car is moving forward; traffic is present ahead."
                if cats == {VEH}:
                    rec = "ego-car hits a vehicle" if ego else "vehicle drives into another vehicle"
                    reason = "A collision occurs with the ego car." if ego else "Two vehicles collide ahead."
                elif PED in cats and VEH in cats:
                    rec = "ego-car hits a pedestrian" if ego else "many cars/pedestrians/cyclists collided"
                    reason = "A pedestrian is struck near the ego lane." if ego else "A collision occurs involving a pedestrian."
                elif BIKE in cats and VEH in cats:
                    rec = "ego-car hits a crossing cyclist" if ego else "many cars/pedestrians/cyclists collided"
                    reason = "A cyclist is struck on the road." if ego else "A collision occurs involving a cyclist."
                elif ANIM in cats and VEH in cats:
                    rec = "ego-car hit an animal" if ego else "animal on the road"
                    reason = "A vehicle collides with an animal."
                elif OBST in cats and VEH in cats:
                    rec = "vehicle hit by obstacle" if ego else "obstacle hits a vehicle"
                    reason = "A moving obstacle collides with a vehicle."
                elif OBST in cats and PED in cats:
                    rec = "obstacle hits a pedestrian"
                    reason = "A moving obstacle collides with a pedestrian."
                else:
                    rec = "unknown"; reason = "A collision occurs in front of the ego car."

                # refine recognition by actors present
                if na > 0 and "pedestrian" not in rec and "cycl" not in rec:
                    rec = "ego-car hit an animal" if ego else "animal on the road"
                    reason = "A collision occurs involving an animal." if ego else "An animal caused a hazardous situation."
                elif npd > 0 and "pedestrian" not in rec:
                    rec = "ego-car hits a pedestrian" if ego else "vehicle collided near pedestrians"
                    reason = "A pedestrian is struck near the ego lane." if ego else "A collision occurs near pedestrians."
                elif nb > 0 and ("cycl" not in rec and "bicycle" not in rec):
                    rec = "ego-car hits a crossing cyclist" if ego else "vehicle-to-bicycle collision"
                    reason = "A cyclist is struck on the road." if ego else "A vehicle collides with a cyclist."

                if ego and (("pedestrian" in rec) or ("cyclist" in rec) or ("bicycle" in rec)):
                    sev = "3. Ego-car collided with at-least one person or cyclist"
                elif ego:
                    sev = "1. Ego-car collided but did not stop"
                else:
                    sev = "6. One or Multiple vehicles collided but ego-car is fine" if len(multi_pairs) >= 2 else "4. Other cars collided with person/car/object but ego-car is ok"

                ciou = min(1.0, max_iou / 0.7)
                csup = min(1.0, support / 5.0)
                cdet = min(1.0, pair_conf)
                heat_boost = (args.heat_weight if (args.use_heat and roi_heat_at_trig >= args.heat_gate_acc*1.1) else 0.0)
                plw = max(0.25, 0.45*ciou + 0.35*csup + 0.20*cdet + heat_boost)

        finally:
            if cap is not None: cap.release()
            if hcap is not None: hcap.release()

        row = {
            "video": vid,
            "Incident window start frame": int(start),
            "Incident Detection": int(inc),
            "Crash Severity": sev,
            "Ego-car involved": int(ego),
            "Incident Recognition": rec,
            "Number of Bicyclists/Scooters": int(nb),
            "Number of animals involved": int(na),
            "Number of pedestrians involved": int(npd),
            "Number of vehicles involved (excluding ego-car)": int(nv),
            "Caption Before Incident": before,
            "Reason of Incident": reason,
            "pl_weight": float(np.clip(plw, 0.1, 1.0)),
        }
        row = normalize_row(row)
        rows.append(row)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out = pd.DataFrame(rows, columns=[
        "video","Incident window start frame","Incident Detection","Crash Severity","Ego-car involved","Incident Recognition",
        "Number of Bicyclists/Scooters","Number of animals involved","Number of pedestrians involved","Number of vehicles involved (excluding ego-car)",
        "Caption Before Incident","Reason of Incident","pl_weight"
    ])
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out} with {len(out)} rows")

if __name__ == "__main__":
    main()
