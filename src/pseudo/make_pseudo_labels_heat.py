# src/pseudo/make_pseudo_labels_heat.py
import os, json, argparse, itertools, pandas as pd, numpy as np, cv2
from src.utils.heatmap_video_utils import map_frame_video_to_heat, read_heat_frame, roi_weight

VEH, PED, BIKE, ANIM = "vehicle","pedestrian","bicycle","animal"
REQ_COLS = [
    "video","Incident window start frame","Incident Detection","Crash Severity",
    "Ego-car involved","Incident Recognition",
    "Number of Bicyclists/Scooters","Number of animals involved",
    "Number of pedestrians involved","Number of vehicles involved (excluding ego-car)",
    "Caption Before Incident","Reason of Incident","pl_weight"
]

def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0

def bottom_involved(box, H, frac=0.22):
    return (box[3] / max(H,1.0)) >= (1.0 - frac)

def unique_tracks(dets, cat):
    tids = {d.get("track_id",-1) for d in dets if d["category"]==cat and d.get("track_id",-1)!=-1}
    return len(tids)

def _load_dets(path):
    with open(path, "r") as f: data = json.load(f)
    byf = {}
    for d in data:
        byf.setdefault(int(d["frame"]), []).append(d)
    return byf, data

def pick_recognition(pair_cats, ego_involved, ped_here, bike_here, anim_here):
    if (PED in pair_cats) and (VEH in pair_cats):
        return "ego-car hits a pedestrian" if ego_involved else "many cars/pedestrians/cyclists collided"
    if (BIKE in pair_cats) and (VEH in pair_cats):
        return "ego-car hits a crossing cyclist" if ego_involved else "many cars/pedestrians/cyclists collided"
    if (ANIM in pair_cats) and (VEH in pair_cats):
        return "ego-car hit an animal" if ego_involved else "animal on the road"
    if pair_cats == {VEH}:
        return "vehicle drives into another vehicle"
    if ped_here:  return "pedestrian on the road"
    if bike_here: return "bicycle on road"
    if anim_here: return "animal on the road"
    return "unknown"

def crash_severity(accident, ego_involved, pair_cats, num_veh, ped_hit, bike_hit, anim_hit):
    if not accident: return "0. No Crash"
    if ego_involved:
        if ped_hit or bike_hit: return "3. Ego-car collided with at-least one person or cyclist"
        return "1. Ego-car collided but did not stop"
    if num_veh >= 3: return "6. One or Multiple vehicles collided but ego-car is fine"
    return "4. Other cars collided with person/car/object but ego-car is ok"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="data/metadata.csv")
    ap.add_argument("--det_dir", default="data/detections")
    ap.add_argument("--align_csv", default="data/heatmap_align.csv")
    ap.add_argument("--out", default="data/labels_train.csv")
    # thresholds
    ap.add_argument("--veh_iou", type=float, default=0.30)
    ap.add_argument("--vp_iou",  type=float, default=0.12)
    ap.add_argument("--bottom_frac", type=float, default=0.22)
    # heat usage
    ap.add_argument("--use_heat", action="store_true")
    ap.add_argument("--heat_gate", type=float, default=0.20)
    ap.add_argument("--heat_refine_win", type=int, default=10)
    args = ap.parse_args()

    meta = pd.read_csv(args.metadata)
    align = pd.read_csv(args.align_csv) if os.path.exists(args.align_csv) else pd.DataFrame()
    A = align.set_index("video").to_dict(orient="index") if not align.empty else {}

    rows = []
    for _, r in meta.iterrows():
        vid = str(r["video"])
        frames_v = int(r.get("frames", 0))
        fps_v = float(r.get("fps", 0.0))
        H = int(r.get("height", 720)); W = int(r.get("width", 1280))
        det_json = os.path.join(args.det_dir, f"{vid}.json")

        if not os.path.exists(det_json):
            rows.append({
                "video": vid, "Incident window start frame": max(1, frames_v//2),
                "Incident Detection": -1, "Crash Severity": "0. No Crash", "Ego-car involved": 0,
                "Incident Recognition": "unknown",
                "Number of Bicyclists/Scooters": 0, "Number of animals involved": 0,
                "Number of pedestrians involved": 0, "Number of vehicles involved (excluding ego-car)": 0,
                "Caption Before Incident": "Ego-car is driving on a road.",
                "Reason of Incident": "No incident occurs.",
                "pl_weight": 0.1
            }); continue

        byf, flat = _load_dets(det_json)
        n_bike = unique_tracks(flat, BIKE)
        n_anim = unique_tracks(flat, ANIM)
        n_ped  = unique_tracks(flat, PED)
        n_veh  = unique_tracks(flat, VEH)

        # heatmap capture if available
        hcap = None; hrow = A.get(vid, None)
        if args.use_heat and hrow and isinstance(hrow.get("heatmap_path",""), str) and os.path.exists(hrow["heatmap_path"]):
            hcap = cv2.VideoCapture(hrow["heatmap_path"])
            frames_h = int(hrow.get("frames_heat", 0)); fps_h = float(hrow.get("fps_heat", 0.0))
            method = hrow.get("method","linear"); scale = float(hrow.get("scale",1.0))
            offset = int(hrow.get("offset_h_frames",0))
        else:
            frames_h=fps_h=0.0; method="linear"; scale=1.0; offset=0

        def heat_score_at(fidx:int):
            if not hcap: return 0.0
            ih = map_frame_video_to_heat(fidx, frames_v, fps_v, frames_h, fps_h, method, scale, offset)
            heat = read_heat_frame(hcap, ih)
            if heat is None: return 0.0
            dets = byf.get(int(fidx), [])
            if not dets: return float(heat.mean())
            roi_vals = [roi_weight(heat, tuple(d["bbox_xyxy"])) for d in dets]
            return float(0.5*heat.mean() + 0.5*(np.mean(roi_vals) if roi_vals else 0.0))

        accident=False; hazard=False; start_f=max(1,frames_v//2)
        ego_hit=False; pair_cats=set(); ped_hit=bike_hit=anim_hit=False
        max_iou=0.0; support=0; avg_pair_conf=0.0

        # scan collisions
        for f in sorted(byf.keys()):
            dets = byf[f]; trig=False
            best_iou=0.0; best_conf=0.0
            for i in range(len(dets)):
                for j in range(i+1, len(dets)):
                    di, dj = dets[i], dets[j]
                    ci, cj = di["category"], dj["category"]
                    thr = args.veh_iou if (ci==VEH and cj==VEH) else args.vp_iou
                    iou = iou_xyxy(di["bbox_xyxy"], dj["bbox_xyxy"])
                    if iou >= thr:
                        if args.use_heat and heat_score_at(f) < args.heat_gate:
                            continue
                        accident=True; trig=True; pair_cats={ci,cj}; start_f=f
                        ego_hit = bottom_involved(di["bbox_xyxy"], H, args.bottom_frac) or bottom_involved(dj["bbox_xyxy"], H, args.bottom_frac)
                        ped_hit = PED in pair_cats; bike_hit = BIKE in pair_cats; anim_hit = ANIM in pair_cats
                        best_iou = iou; best_conf = 0.5*di.get("conf",0.5)+0.5*dj.get("conf",0.5)
                        break
                if trig: break
            if accident:
                # local support around start
                for ff in range(max(1,start_f-2), min(frames_v,start_f+2)+1):
                    for i in range(len(byf.get(ff,[]))):
                        for j in range(i+1,len(byf.get(ff,[]))):
                            di, dj = byf[ff][i], byf[ff][j]
                            ci, cj = di["category"], dj["category"]
                            thr = args.veh_iou if (ci==VEH and cj==VEH) else args.vp_iou
                            if iou_xyxy(di["bbox_xyxy"], dj["bbox_xyxy"]) >= thr:
                                support += 1
                max_iou = best_iou; avg_pair_conf = best_conf
                break

        cats_hazard=set()
        if not accident:
            # hazard: strong bottom zone presence (ego proximity) gated by heat
            for f in sorted(byf.keys()):
                bz = [d for d in byf[f] if d["category"] in (PED,BIKE,VEH,ANIM)
                      and bottom_involved(d["bbox_xyxy"], H, args.bottom_frac*1.3)]
                if bz:
                    if not args.use_heat or heat_score_at(f) >= args.heat_gate:
                        hazard=True; start_f=f; cats_hazard={d["category"] for d in bz}; ego_hit=True
                        break

        # refine start by heat peak before trigger
        if (accident or hazard) and args.use_heat and hcap:
            lo = max(1, start_f - args.heat_refine_win); hi = start_f
            best_f, best_s = start_f, -1.0
            for ff in range(lo, hi+1):
                s = heat_score_at(ff)
                if s > best_s: best_s, best_f = s, ff
            start_f = int(best_f)

        inc_det = 1 if accident else (0 if hazard else -1)
        cats_for_rec = pair_cats if accident else (cats_hazard if hazard else set())
        rec = pick_recognition(cats_for_rec, ego_hit, n_ped>0, n_bike>0, n_anim>0)
        sev = crash_severity(accident, ego_hit, pair_cats, n_veh, ped_hit, bike_hit, anim_hit)
        ego = 1 if ego_hit else 0

        # captions (simple)
        if inc_det == -1:
            before = "Ego-car is driving on a normal road with no issues visible."
            reason = "No incident occurs."
        elif inc_det == 0:
            before = "Ego-car is driving when traffic and objects appear closer ahead."
            reason = "A road user moves into the ego lane area causing a hazardous situation."
        else:
            before = "Ego-car is moving forward; traffic is present ahead."
            if rec == "vehicle drives into another vehicle":
                reason = "Two vehicles collide ahead."
            elif "pedestrian" in rec:
                reason = "A pedestrian is struck near the ego lane."
            elif "cyclist" in rec:
                reason = "A cyclist is struck on the road."
            elif "animal" in rec:
                reason = "A vehicle collides with an animal."
            else:
                reason = "A collision occurs in front of the ego car."

        # -------- confidence -> pl_weight --------
        conf = 0.2  # base
        if inc_det == 1:
            # combine normalized IoU peak, local support, and pair conf + heat gate effect
            c_iou = min(1.0, max_iou / 0.7)
            c_sup = min(1.0, support / 4.0)
            c_det = min(1.0, avg_pair_conf)
            conf = 0.5*c_iou + 0.3*c_sup + 0.2*c_det
        elif inc_det == 0:
            # hazard confidence from bottom proximity + heat gate
            conf = 0.5 + (0.2 if args.use_heat else 0.0)
        else:
            conf = 0.6  # confident no-incident if no triggers

        rows.append({
            "video": vid,
            "Incident window start frame": int(start_f),
            "Incident Detection": int(inc_det),
            "Crash Severity": sev,
            "Ego-car involved": int(ego),
            "Incident Recognition": rec,
            "Number of Bicyclists/Scooters": int(n_bike),
            "Number of animals involved": int(n_anim),
            "Number of pedestrians involved": int(n_ped),
            "Number of vehicles involved (excluding ego-car)": int(n_veh),
            "Caption Before Incident": before,
            "Reason of Incident": reason,
            "pl_weight": float(np.clip(conf, 0.05, 1.0))
        })

        if hcap: hcap.release()

    out = pd.DataFrame(rows, columns=REQ_COLS)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out} with {len(out)} rows")

if __name__ == "__main__":
    main()
