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
    # idx is 1-based in many JSONs; CAP_PROP_POS_FRAMES is 0-based — using idx-1 is safe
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
        g0 = g0[y1:y2, x1:x2]
        g1 = g1[y1:y2, x1:x2]
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.1, 0)
    mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
    return float(np.median(mag))

def near_miss(byf, H, W, bottom_frac=0.15):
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
    ap.add_argument("--videos_dir", default="data_raw/videos", help="for motion gating")
    ap.add_argument("--out", default="data/labels_train.csv")
    # thresholds
    ap.add_argument("--veh_iou", type=float, default=0.25)
    ap.add_argument("--vp_iou", type=float, default=0.08)
    ap.add_argument("--bottom_frac", type=float, default=0.15)
    ap.add_argument("--flow_thresh", type=float, default=0.15, help="median flow (px) within union boxes to accept dynamic interaction")
    ap.add_argument("--support_frames", type=int, default=2, help="min frames with overlap near trigger")
    # QoL
    ap.add_argument("--limit", type=int, default=0, help="process only the first N videos (debug)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--no_flow", action="store_true", help="disable motion gating (debug)")
    args = ap.parse_args()

    meta = pd.read_csv(args.metadata)
    total = len(meta)
    rows = []

    for idx, (_, r) in enumerate(meta.iterrows(), start=1):
        if args.limit and idx > args.limit:
            break

        vid = str(r["video"])
        H = int(r.get("height", 720)); W = int(r.get("width", 1280))
        F = int(r.get("frames", 0))
        detp = os.path.join(args.det_dir, f"{vid}.json")
        vpath = os.path.join(args.videos_dir, f"{vid}.mp4")

        if args.verbose and (idx % 10 == 1 or idx == total or args.limit):
            print(f"[{idx}/{total}] processing video {vid}")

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

            # ACCIDENT: overlap + MOTION (reject parked cars)
            cap = cv2.VideoCapture(vpath) if (not args.no_flow and os.path.exists(vpath)) else None
            accident = False; cats = set(); trig_f = None; max_i = 0.0; pair_conf = 0.0; support = 0
            try:
                for f in sorted(byf.keys()):
                    dets = byf[f]
                    hit = False
                    for i in range(len(dets)):
                        for j in range(i + 1, len(dets)):
                            di, dj = dets[i], dets[j]
                            ci, cj = di["category"], dj["category"]
                            thr = args.veh_iou if (ci == VEH and cj == VEH) else args.vp_iou
                            iou = iou_xyxy(di["bbox_xyxy"], dj["bbox_xyxy"])
                            if iou >= thr:
                                motion_ok = True
                                if cap is not None:
                                    x1 = min(di["bbox_xyxy"][0], dj["bbox_xyxy"][0]); y1 = min(di["bbox_xyxy"][1], dj["bbox_xyxy"][1])
                                    x2 = max(di["bbox_xyxy"][2], dj["bbox_xyxy"][2]); y2 = max(di["bbox_xyxy"][3], dj["bbox_xyxy"][3])
                                    m0 = median_flow_mag(cap, max(1, f - 1), f, roi=(x1, y1, x2, y2))
                                    m1 = median_flow_mag(cap, f, min(F, f + 1), roi=(x1, y1, x2, y2))
                                    motion_ok = (max(m0, m1) >= args.flow_thresh)
                                if not motion_ok:
                                    continue  # parked/very slow → not an accident
                                accident = True; trig_f = f; cats = {ci, cj}
                                ego = int(bottom(di["bbox_xyxy"], H, args.bottom_frac) or bottom(dj["bbox_xyxy"], H, args.bottom_frac))
                                max_i = max(max_i, iou)
                                pair_conf = max(pair_conf, 0.5 * di.get("conf", 0.5) + 0.5 * dj.get("conf", 0.5))
                                hit = True; break
                        if hit: break
                    if accident: break
            finally:
                if cap is not None:
                    cap.release()

            # local support around trigger
            if accident and trig_f is not None:
                lo, hi = max(1, trig_f - 3), min(F, trig_f + 3)
                for ff in range(lo, hi + 1):
                    dets = byf.get(ff, [])
                    for i in range(len(dets)):
                        for j in range(i + 1, len(dets)):
                            di, dj = dets[i], dets[j]
                            thr = args.veh_iou if (di["category"] == VEH and dj["category"] == VEH) else args.vp_iou
                            if iou_xyxy(di["bbox_xyxy"], dj["bbox_xyxy"]) >= thr:
                                support += 1
                if support < args.support_frames:
                    accident = False  # too flimsy
                else:
                    start = trig_f

            # HAZARD: near-miss / ego-zone intrusion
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

            # finalize accident fields
            if accident:
                inc = 1
                before = "Ego-car is moving forward; traffic is present ahead."
                if cats == {VEH}:
                    rec = "vehicle drives into another vehicle"; reason = "Two vehicles collide ahead."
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
                sev = ("3. Ego-car collided with at-least one person or cyclist" if ego and (("pedestrian" in rec) or ("cyclist" in rec))
                       else ("1. Ego-car collided but did not stop" if ego else ("6. One or Multiple vehicles collided but ego-car is fine" if nv >= 3 else "4. Other cars collided with person/car/object but ego-car is ok")))
                # confidence (motion already enforced)
                ciou = min(1.0, max_i / 0.7)
                csup = min(1.0, support / 5.0)
                cdet = min(1.0, pair_conf)
                plw = max(0.2, 0.45 * ciou + 0.35 * csup + 0.20 * cdet)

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
    # On Windows, sometimes ANSI colors need enabling; not required here, but keep the main guard!
    main()
