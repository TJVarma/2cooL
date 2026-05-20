# src/pseudo/make_pseudo_labels_v4h.py
import os, json, argparse, math
import numpy as np, pandas as pd, cv2

VEH, PED, BIKE, ANIM = "vehicle", "pedestrian", "bicycle", "animal"

# ---------- geometry / utils ----------
def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - by1) * (by2 - by1) - inter if False else (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter / ua if ua > 0 else 0.0

def area(b): x1, y1, x2, y2 = b; return max(0, x2 - x1) * max(0, y2 - y1)
def center(b): x1, y1, x2, y2 = b; return (0.5*(x1+x2), 0.5*(y1+y2))
def bottom(b, H, frac): return (b[3] / max(H, 1.0)) >= (1.0 - frac)

def load_dets(path):
    with open(path) as f: data = json.load(f)
    byf = {}
    for d in data:
        byf.setdefault(int(d["frame"]), []).append(d)
    return byf, data

def uniq_tracks(all_dets, cat):
    return len({d.get("track_id",-1) for d in all_dets if d["category"]==cat and d.get("track_id",-1)!=-1})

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

def find_prev_match(d_now, prev_dets, want_cat, require_track=True):
    tid = d_now.get("track_id", -1)
    cand = [d for d in prev_dets if d["category"] == want_cat]
    if require_track and tid != -1:
        for d in cand:
            if d.get("track_id", -1) == tid:
                return d
    # fallback IoU
    best, best_i = None, 0.0
    for d in cand:
        i = iou_xyxy(d_now["bbox_xyxy"], d["bbox_xyxy"])
        if i > best_i: best_i, best = i, d
    return best

# ---------- heatmap helpers (self-contained) ----------
def _open_heatcap(row):
    p = row.get("heatmap_path", None)
    if not isinstance(p, str) or not os.path.exists(p): return None
    cap = cv2.VideoCapture(p)
    if not cap or not cap.isOpened(): return None
    return cap

def _map_vid_to_heat(f_vid, fps_vid, frames_vid, row):
    # row fields from heatmap_align.csv: method, scale, offset_h_frames, fps_heat, frames_heat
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
    ih = max(1, min(frames_h if frames_h>0 else ih, ih))
    return ih

def _read_heat_frame(cap, idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(idx)-1))
    ok, im = cap.read()
    if not ok: return None
    if im.ndim == 3:
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    else:
        gray = im
    # normalize to [0,1]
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
def in_road_roi(b, W, H):
    # Simple trapezoid ROI (bottom 60% of image, centered) — tweak if you have a road mask
    x1,y1,x2,y2 = b
    cy = 0.5*(y1+y2)
    return cy >= 0.4*H

def track_center_speed(curr_box, prev_box):
    cx1, cy1 = center(prev_box); cx2, cy2 = center(curr_box)
    return math.hypot(cx2-cx1, cy2-cy1)

def build_prev_index(prev_dets):
    by_tid = {}
    for d in prev_dets:
        tid = d.get("track_id", -1)
        if tid != -1:
            by_tid[tid] = d
    return by_tid

def is_rider(person_box, cycle_boxes, iou_thr):
    return any(iou_xyxy(person_box, cb) >= iou_thr for cb in cycle_boxes)

def bbox_mean_flow(cap, f, F, box, tau_glob=None):
    if cap is None: 
        return 0.0, 0.0
    x1,y1,x2,y2 = map(int, box)
    # local (bbox) flow
    fr0, fr1 = max(1, f-1), f
    fr2 = min(F, f+1)
    roi = (x1,y1,x2,y2)
    loc = max(
        median_flow_mag(cap, fr0, fr1, roi=roi),
        median_flow_mag(cap, fr1, fr2, roi=roi),
    )
    # global flow (context)
    glob = max(
        median_flow_mag(cap, fr0, fr1, roi=None),
        median_flow_mag(cap, fr1, fr2, roi=None),
    )
    return loc, glob

def compute_counts(byf, start_f, F, args, W, H, cap=None):
    """
    Count unique tracks in a window around start_f, with motion/ROI/persistence.
    Returns: nb, na, npd, nv and helper info for recognition.
    """
    if start_f is None or start_f <= 0:
        return 0,0,0,0, {"persons":set(),"cycles":set(),"animals":set(),"vehicles":set()}
    win = args.count_win_crash if args.count_win_crash>0 else 30
    lo, hi = max(1, start_f-win), min(F, start_f+win)
    seen = {}  # tid -> dict(class, first, last, moving, road)
    cycles_by_f = {}  # frame -> list of cycle boxes

    # First pass: gather per-frame detections, mark cycles
    for f in range(lo, hi+1):
        dets = byf.get(f, [])
        # collect cycle boxes for rider test
        cboxes = [d["bbox_xyxy"] for d in dets if d["category"] in ("bicycle","motorcycle")]
        cycles_by_f[f] = cboxes
        prev_map = build_prev_index(byf.get(f-1, []))
        for d in dets:
            tid = d.get("track_id", -1)
            if tid == -1: 
                continue
            cls = d["category"]
            box = d["bbox_xyxy"]
            # road ROI gate
            in_road = in_road_roi(box, W, H)
            # motion gate: bbox flow or center speed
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

    # Second pass: persistence + rider split + parked filter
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

            if cls == "person":
                if is_rider(box, cboxes, args.rider_iou):
                    rider_ids.add(tid); info["cycles"].add(tid)
                else:
                    ped_ids.add(tid); info["persons"].add(tid)
            elif cls in ("dog","cat","horse","cow","sheep","bird","animal"):
                anim_ids.add(tid); info["animals"].add(tid)
            elif cls in ("car","bus","truck","train","motorcycle","bicycle","vehicle"):
                # parked filter
                if not rec["moving"]:
                    continue
                veh_ids.add(tid); info["vehicles"].add(tid)

    nb = len(rider_ids)
    na = len(anim_ids)
    npd = len(ped_ids)
    nv = len(veh_ids)
    return nb, na, npd, nv, info

def normalize_row(row):
    # hard consistency at the end
    if "no crash" in row["Crash Severity"].strip().lower():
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

    row["Incident window start frame"] = int(max(1, round(float(row.get("Incident window start frame", 1)))))
    if row.get("Incident Detection", 0) == 1 and not str(row.get("Incident Recognition","")).strip():
        row["Incident Recognition"] = "unknown"
    if (row.get("Incident Recognition") not in ("", None, "unknown")) and not str(row.get("Caption Before Incident","")).strip():
        row["Caption Before Incident"] = "Ego-car is driving; scene elements appear ahead."
    return row


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count_win_crash", type=int, default=30, help="±frames around crash start to count actors")
    ap.add_argument("--count_win_haz",   type=int, default=60, help="±frames around hazard start to count actors")
    ap.add_argument("--min_persist",     type=int, default=6,  help="frames a track must persist to be counted")
    ap.add_argument("--rider_iou",       type=float, default=0.25, help="IoU(person, cycle) to classify rider")
    ap.add_argument("--flow_bbox_tau",   type=float, default=0.8, help="min mean flow in bbox to accept as moving")
    ap.add_argument("--parked_speed_eps",type=float, default=0.05, help="track speed (px/frame) below this = parked")

    ap.add_argument("--metadata", default="data/metadata.csv")
    ap.add_argument("--det_dir", default="data/detections")
    ap.add_argument("--videos_dir", default="data_raw/videos")
    ap.add_argument("--align_csv", default="data/heatmap_align.csv")
    ap.add_argument("--out", default="data/labels_train.csv")

    # motion / overlap thresholds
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
    ap.add_argument("--heat_gate_acc", type=float, default=0.18, help="if heat below AND flow marginal, reject accident")
    ap.add_argument("--heat_gate_haz", type=float, default=0.15, help="prefer hazard frames above this")
    ap.add_argument("--heat_refine_win", type=int, default=10, help="backward window to peak heat for start")
    ap.add_argument("--heat_weight", type=float, default=0.25, help="confidence boost when heat agrees")

    # filtering / debug
    ap.add_argument("--ids", type=str, default="", help="comma-separated video ids to process only these")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--no_flow", action="store_true", help="disable motion gating (debug)")
    args = ap.parse_args()

    meta = pd.read_csv(args.metadata)
    align = pd.read_csv(args.align_csv) if (args.use_heat and os.path.exists(args.align_csv)) else pd.DataFrame()
    A = align.set_index("video").to_dict(orient="index") if not align.empty else {}

    idset = set(s.strip() for s in args.ids.split(",") if s.strip()) if args.ids else None
    if idset:
        meta = meta[meta["video"].astype(str).isin(idset)].reset_index(drop=True)
    if args.limit and len(meta) > args.limit:
        meta = meta.iloc[:args.limit].copy()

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

        if os.path.exists(detp):
            byf, flat = load_dets(detp)
            # Defer counting until we know start frame; we'll compute counts inside a window with gates.
            nb = na = npd = nv = 0

            cap = cv2.VideoCapture(vpath) if (not args.no_flow and os.path.exists(vpath)) else None
            accident=False; cats=set(); trig_f=None; max_iou=0.0; pair_conf=0.0; support=0; multi_pairs=set()
            roi_heat_at_trig = 0.0

            try:
                frames_sorted = sorted(byf.keys())
                for f in frames_sorted:
                    dets = byf[f]; prev_dets = byf.get(f-1, []); next_dets = byf.get(f+1, [])
                    hit=False
                    for i in range(len(dets)):
                        for j in range(i+1, len(dets)):
                            di, dj = dets[i], dets[j]
                            ci, cj = di["category"], dj["category"]
                            thr = args.veh_iou if (ci==VEH and cj==VEH) else args.vp_iou
                            iou_now = iou_xyxy(di["bbox_xyxy"], dj["bbox_xyxy"])
                            if iou_now < thr: continue

                            # motion gate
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
                            if not motion_ok: continue

                            # relative motion or area growth
                            img_diag = math.hypot(W,H)
                            rel_ok = grow_ok = False
                            dpi = find_prev_match(di, prev_dets, ci, require_track=True)
                            dpj = find_prev_match(dj, prev_dets, cj, require_track=True)
                            if dpi is not None and dpj is not None:
                                c_now_i, c_prev_i = center(di["bbox_xyxy"]), center(dpi["bbox_xyxy"])
                                c_now_j, c_prev_j = center(dj["bbox_xyxy"]), center(dpj["bbox_xyxy"])
                                mv_i = math.hypot(c_now_i[0]-c_prev_i[0], c_now_i[1]-c_prev_i[1]) / max(img_diag,1.0)
                                mv_j = math.hypot(c_now_j[0]-c_prev_j[0], c_now_j[1]-c_prev_j[1]) / max(img_diag,1.0)
                                rel_ok = (mv_i >= args.rel_speed) or (mv_j >= args.rel_speed)
                                a_prev = area(dpi["bbox_xyxy"]) + area(dpj["bbox_xyxy"])
                                a_now  = area(di["bbox_xyxy"])  + area(dj["bbox_xyxy"])
                                grow_ok = (a_prev > 0) and ((a_now - a_prev)/a_prev >= args.area_grow)
                            if not (rel_ok or grow_ok): continue

                            # soft heat check (only reduces false positives)
                            if args.use_heat:
                                hs = heat_score_at(f, union_roi=union_roi)
                                roi_heat_at_trig = hs
                                # if both heat and ROI flow are low → likely parked/crowded ⇒ reject
                                if hs < args.heat_gate_acc and flow_roi < (args.flow_roi * 1.1):
                                    continue

                            # accept candidate accident
                            accident=True; trig_f=f; cats={ci,cj}
                            ego = int(bottom(di["bbox_xyxy"], H, args.bottom_frac) or bottom(dj["bbox_xyxy"], H, args.bottom_frac))
                            max_iou = max(max_iou, iou_now)
                            pair_conf = max(pair_conf, 0.5*di.get("conf",0.5)+0.5*dj.get("conf",0.5))
                            hit=True; break
                        if hit: break
                    if accident: break

                # support + multi-pair + parked-lot filter
                if accident and trig_f is not None:
                    lo, hi = max(1, trig_f-3), min(F, trig_f+3)
                    for ff in range(lo, hi+1):
                        dets = byf.get(ff, [])
                        for i in range(len(dets)):
                            for j in range(i+1, len(dets)):
                                di, dj = dets[i], dets[j]
                                ci, cj = di["category"], dj["category"]
                                thr = args.veh_iou if (ci==VEH and cj==VEH) else args.vp_iou
                                if iou_xyxy(di["bbox_xyxy"], dj["bbox_xyxy"]) >= thr:
                                    support += 1
                                    if ci==VEH and cj==VEH:
                                        ti, tj = di.get("track_id",-1), dj.get("track_id",-1)
                                        if ti!=-1 and tj!=-1:
                                            multi_pairs.add(tuple(sorted((ti,tj))))

                    if cap is not None and nv >= 4:
                        gflow = max(
                            median_flow_mag(cap, max(1, trig_f-1), trig_f, roi=None),
                            median_flow_mag(cap, trig_f, min(F, trig_f+1), roi=None),
                        )
                        # crowd + low global motion + low heat around trigger + weak support → not accident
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

            finally:
                if cap is not None: cap.release()
                if hcap is not None: hcap.release()

            # Not accident → hazard with heat help
            if not accident:
                hazard, hf = near_miss(byf, H, W, bottom_frac=args.bottom_frac)
                tmp = args.count_win_crash
                args.count_win_crash = args.count_win_haz
                nb, na, npd, nv, info = compute_counts(byf, start, F, args, W, H, cap=None)
                args.count_win_crash = tmp
                if hazard:
                    # if heat available, prefer the hottest of last few near-miss frames
                    if args.use_heat and hcap:
                        # scan a small window around hf for max heat
                        lo = max(1, hf - 6); hi = min(F, hf + 2)
                        cand = [(ff, heat_score_at(ff)) for ff in range(lo, hi+1)]
                        hf = max(cand, key=lambda t:t[1])[0] if cand else hf
                    inc = 0; start = hf; ego = 1
                    present = {d["category"] for d in byf.get(hf, [])}
                    if PED in present:   rec = "pedestrian on the road"
                    elif BIKE in present: rec = "bicycle on road"
                    elif ANIM in present: rec = "animal on the road"
                    else: rec = "vehicle overtakes"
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
                else:
                    rec = "unknown"; reason = "A collision occurs in front of the ego car."

                if ego and (("pedestrian" in rec) or ("cyclist" in rec)):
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

        rows.append({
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
        })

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
