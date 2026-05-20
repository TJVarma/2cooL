import os, json, argparse, math
import numpy as np, pandas as pd, cv2

VEH, PED, BIKE, ANIM = "vehicle", "pedestrian", "bicycle", "animal"

def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0

def area(b): x1, y1, x2, y2 = b; return max(0, x2 - x1) * max(0, y2 - y1)
def center(b): x1, y1, x2, y2 = b; return (0.5 * (x1 + x2), 0.5 * (y1 + y2))
def bottom(b, H, frac): return (b[3] / max(H, 1.0)) >= (1.0 - frac)

def load_dets(p):
    with open(p) as f: data = json.load(f)
    byf = {}
    for d in data:
        byf.setdefault(int(d["frame"]), []).append(d)
    return byf, data

def uniq_tracks(dets, cat):
    return len({d.get("track_id", -1) for d in dets if d["category"] == cat and d.get("track_id", -1) != -1})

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
    mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
    return float(np.median(mag))

def find_prev_match(d_now, prev_dets, want_cat, require_track=True):
    """Return previous det matching track_id (preferred) or best IoU with same category."""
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
        if i > best_i:
            best_i, best = i, d
    return best

def near_miss(byf, H, W, bottom_frac=0.15):
    """Hazard if any road user intrudes deep ego zone or very large bbox appears."""
    for f in sorted(byf.keys()):
        for d in byf[f]:
            if d["category"] in (PED, BIKE, VEH, ANIM):
                b = d["bbox_xyxy"]
                if bottom(b, H, bottom_frac) or area(b) >= 0.20 * W * H:
                    return True, f
    return False, -1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="data/metadata.csv")
    ap.add_argument("--det_dir", default="data/detections")
    ap.add_argument("--videos_dir", default="data_raw/videos")
    ap.add_argument("--out", default="data/labels_train.csv")
    # thresholds (tuned to avoid parked-car false positives)
    ap.add_argument("--veh_iou", type=float, default=0.25)
    ap.add_argument("--vp_iou",  type=float, default=0.08)
    ap.add_argument("--bottom_frac", type=float, default=0.15)
    ap.add_argument("--flow_roi", type=float, default=0.22, help="min median ROI flow to accept dynamic interaction")
    ap.add_argument("--flow_global", type=float, default=0.07, help="global flow below this suggests static scene")
    ap.add_argument("--rel_speed", type=float, default=0.012, help="min normalized center movement between frames")
    ap.add_argument("--area_grow", type=float, default=0.08, help="min area growth ratio to accept approach")
    ap.add_argument("--support_frames", type=int, default=2)
    # filtering / debug
    ap.add_argument("--ids", type=str, default="", help="comma-separated video ids to process only these")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--no_flow", action="store_true", help="disable motion gating (debug)")
    args = ap.parse_args()

    meta = pd.read_csv(args.metadata)
    idset = set([s.strip() for s in args.ids.split(",") if s.strip()]) if args.ids else None
    if idset:
        meta = meta[meta["video"].astype(str).isin(idset)].reset_index(drop=True)
    if args.limit and len(meta) > args.limit:
        meta = meta.iloc[:args.limit].copy()

    total = len(meta)
    rows = []

    for idx, r in enumerate(meta.itertuples(index=False), start=1):
        vid = str(getattr(r, "video"))
        H = int(getattr(r, "height", 720)); W = int(getattr(r, "width", 1280))
        F = int(getattr(r, "frames", 0))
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

        if os.path.exists(detp):
            byf, flat = load_dets(detp)
            nb, na, npd, nv = (uniq_tracks(flat, BIKE), uniq_tracks(flat, ANIM),
                               uniq_tracks(flat, PED),  uniq_tracks(flat, VEH))

            cap = cv2.VideoCapture(vpath) if (not args.no_flow and os.path.exists(vpath)) else None
            accident = False; cats = set(); trig_f = None; max_iou = 0.0; pair_conf = 0.0; support = 0
            multi_pairs = set()

            try:
                frames_sorted = sorted(byf.keys())
                for f in frames_sorted:
                    dets = byf[f]
                    prev_dets = byf.get(f-1, [])
                    next_dets = byf.get(f+1, [])
                    hit = False

                    for i in range(len(dets)):
                        for j in range(i + 1, len(dets)):
                            di, dj = dets[i], dets[j]
                            ci, cj = di["category"], dj["category"]
                            thr = args.veh_iou if (ci == VEH and cj == VEH) else args.vp_iou
                            iou_now = iou_xyxy(di["bbox_xyxy"], dj["bbox_xyxy"])
                            if iou_now < thr:
                                continue

                            # --- motion gating ---
                            motion_ok = True
                            flow_roi = 0.0; flow_glob = 0.0
                            if cap is not None:
                                x1 = min(di["bbox_xyxy"][0], dj["bbox_xyxy"][0]); y1 = min(di["bbox_xyxy"][1], dj["bbox_xyxy"][1])
                                x2 = max(di["bbox_xyxy"][2], dj["bbox_xyxy"][2]); y2 = max(di["bbox_xyxy"][3], dj["bbox_xyxy"][3])
                                flow_roi = max(
                                    median_flow_mag(cap, max(1, f - 1), f, roi=(x1, y1, x2, y2)),
                                    median_flow_mag(cap, f, min(F, f + 1), roi=(x1, y1, x2, y2)),
                                )
                                flow_glob = max(
                                    median_flow_mag(cap, max(1, f - 1), f, roi=None),
                                    median_flow_mag(cap, f, min(F, f + 1), roi=None),
                                )
                                motion_ok = flow_roi >= args.flow_roi or flow_glob >= (args.flow_roi * 0.8)

                            if not motion_ok:
                                continue  # parked/very slow → not an accident

                            # --- relative motion / area growth ---
                            img_diag = math.hypot(W, H)
                            rel_ok = False; grow_ok = False

                            dpi = find_prev_match(di, prev_dets, ci, require_track=True)
                            dpj = find_prev_match(dj, prev_dets, cj, require_track=True)

                            if dpi is not None and dpj is not None:
                                c_now_i = center(di["bbox_xyxy"]); c_prev_i = center(dpi["bbox_xyxy"])
                                c_now_j = center(dj["bbox_xyxy"]); c_prev_j = center(dpj["bbox_xyxy"])
                                # mean relative movement magnitude normalized
                                mv_i = math.hypot(c_now_i[0]-c_prev_i[0], c_now_i[1]-c_prev_i[1]) / max(img_diag,1.0)
                                mv_j = math.hypot(c_now_j[0]-c_prev_j[0], c_now_j[1]-c_prev_j[1]) / max(img_diag,1.0)
                                rel_ok = (mv_i >= args.rel_speed) or (mv_j >= args.rel_speed)

                                a_prev = area(dpi["bbox_xyxy"]) + area(dpj["bbox_xyxy"])
                                a_now  = area(di["bbox_xyxy"])  + area(dj["bbox_xyxy"])
                                grow_ok = (a_prev > 0) and ((a_now - a_prev)/a_prev >= args.area_grow)

                            # Require either relative motion or area growth
                            if not (rel_ok or grow_ok):
                                continue

                            # Passed all gates → candidate accident
                            accident = True; trig_f = f; cats = {ci, cj}
                            ego = int(bottom(di["bbox_xyxy"], H, args.bottom_frac) or bottom(dj["bbox_xyxy"], H, args.bottom_frac))
                            max_iou = max(max_iou, iou_now)
                            pair_conf = max(pair_conf, 0.5 * di.get("conf", 0.5) + 0.5 * dj.get("conf", 0.5))
                            hit = True; break
                        if hit: break
                    if accident: break

                # local support and multi-pair evidence
                if accident and trig_f is not None:
                    lo, hi = max(1, trig_f - 3), min(F, trig_f + 3)
                    for ff in range(lo, hi + 1):
                        dets = byf.get(ff, [])
                        for i in range(len(dets)):
                            for j in range(i + 1, len(dets)):
                                di, dj = dets[i], dets[j]
                                ci, cj = di["category"], dj["category"]
                                thr = args.veh_iou if (ci == VEH and cj == VEH) else args.vp_iou
                                if iou_xyxy(di["bbox_xyxy"], dj["bbox_xyxy"]) >= thr:
                                    support += 1
                                    # count distinct vehicle pairs for severity 6 decision
                                    if ci == VEH and cj == VEH:
                                        ti = di.get("track_id", -1); tj = dj.get("track_id", -1)
                                        if ti != -1 and tj != -1:
                                            multi_pairs.add(tuple(sorted((ti, tj))))

                    # parking-lot / static-scene filter:
                    # if many vehicles and both flows are tiny around trigger → not accident
                    if cap is not None and nv >= 4 and trig_f is not None:
                        x1 = y1 = 0; x2 = W - 1; y2 = H - 1
                        gflow = max(
                            median_flow_mag(cap, max(1, trig_f - 1), trig_f, roi=None),
                            median_flow_mag(cap, trig_f, min(F, trig_f + 1), roi=None),
                        )
                        if gflow < args.flow_global and support < (args.support_frames + 1):
                            accident = False  # likely parked/crowded scene

                    if support < args.support_frames:
                        accident = False
                    else:
                        start = trig_f

            finally:
                if cap is not None:
                    cap.release()

            # HAZARD if not accident
            if not accident:
                hazard, hf = near_miss(byf, H, W, bottom_frac=args.bottom_frac)
                if hazard:
                    inc = 0; start = hf; ego = 1
                    present = {d["category"] for d in byf.get(hf, [])}
                    if PED in present:   rec = "pedestrian on the road"
                    elif BIKE in present: rec = "bicycle on road"
                    elif ANIM in present: rec = "animal on the road"
                    else: rec = "vehicle overtakes"
                    before = "Ego-car is driving when traffic and objects appear closer ahead."
                    reason = "A road user moves into the ego lane area causing a hazardous situation."
                    plw = 0.65
                else:
                    inc = -1; plw = 0.6

            # Finalize accident fields (mapping + severity + confidence)
            if accident:
                inc = 1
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

                # severity
                if ego and (("pedestrian" in rec) or ("cyclist" in rec)):
                    sev = "3. Ego-car collided with at-least one person or cyclist"
                elif ego:
                    sev = "1. Ego-car collided but did not stop"
                else:
                    sev = "6. One or Multiple vehicles collided but ego-car is fine" if len(multi_pairs) >= 2 else "4. Other cars collided with person/car/object but ego-car is ok"

                # confidence
                ciou = min(1.0, max_iou / 0.7)
                csup = min(1.0, support / 5.0)
                cdet = min(1.0, pair_conf)
                plw = max(0.25, 0.45 * ciou + 0.35 * csup + 0.20 * cdet)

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
