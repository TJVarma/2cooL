import os, json, argparse, itertools, math
import numpy as np, pandas as pd, cv2

from src.utils.heatmap_video_utils import (
    map_frame_video_to_heat, read_heat_frame, roi_weight
)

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
    ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter/ua if ua>0 else 0.0

def center(b): x1,y1,x2,y2=b; return ((x1+x2)/2.0,(y1+y2)/2.0)
def area(b): x1,y1,x2,y2=b; return max(0.0,(x2-x1))*max(0.0,(y2-y1))

def bottom_involved(box, H, frac=0.22):
    return (box[3] / max(H,1.0)) >= (1.0 - frac)

def load_dets(path):
    with open(path,"r") as f: data=json.load(f)
    byf={}
    for d in data: byf.setdefault(int(d["frame"]), []).append(d)
    return byf, data

def unique_tracks(all_dets, cat):
    tids = {d.get("track_id",-1) for d in all_dets if d["category"]==cat and d.get("track_id",-1)!=-1}
    return len(tids)

def build_trajectories(byf):
    """Return dict[(cat,track_id)] -> list of (f, center, area, conf, box) sorted by f."""
    traj={}
    for f, dets in byf.items():
        for d in dets:
            tid = d.get("track_id",-1)
            key=(d["category"], tid)
            if tid==-1: # still track short-term using pseudo id per frame sequence
                # give each -1 a unique decreasing id with frame to cluster a bit
                key=(d["category"], (-100000 - f))
            c=center(d["bbox_xyxy"]); a=area(d["bbox_xyxy"])
            traj.setdefault(key, []).append((f, c, a, float(d.get("conf",0.5)), d["bbox_xyxy"]))
    for k in traj: traj[k].sort(key=lambda x:x[0])
    return traj

def min_pair_stats(trajA, trajB, fps, img_diag):
    """Compare two trajectories on overlapping frames; return min distance and approach score."""
    i=j=0; min_d=1e9; best_f=None; approach=0.0; agree=0
    last_d=None
    while i<len(trajA) and j<len(trajB):
        fA, cA, aA, _, _ = trajA[i]
        fB, cB, aB, _, _ = trajB[j]
        if fA==fB:
            dx=(cA[0]-cB[0]); dy=(cA[1]-cB[1])
            d = math.hypot(dx,dy)/max(img_diag,1.0) # normalized
            if d<min_d: min_d=d; best_f=fA
            if last_d is not None:
                # negative slope = approaching; scale by fps
                approach += max(0.0, (last_d - d) * fps)
            last_d=d; agree+=1; i+=1; j+=1
        elif fA<fB:
            i+=1
        else:
            j+=1
    # normalize approach by comparisons
    if agree>0: approach/=agree
    return min_d, approach, best_f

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
    ap=argparse.ArgumentParser()
    ap.add_argument("--metadata", default="data/metadata.csv")
    ap.add_argument("--det_dir", default="data/detections")
    ap.add_argument("--align_csv", default="data/heatmap_align.csv")
    ap.add_argument("--out", default="data/labels_train.csv")
    ap.add_argument("--out_hiconf", default="data/labels_train_hiconf.csv")
    # thresholds
    ap.add_argument("--veh_iou", type=float, default=0.30)
    ap.add_argument("--vp_iou",  type=float, default=0.12)
    ap.add_argument("--bottom_frac", type=float, default=0.22)
    ap.add_argument("--near_dist", type=float, default=0.08, help="normalized diag distance for near-miss")
    ap.add_argument("--approach_min", type=float, default=0.25, help="sum of distance decreases/sec")
    # heat usage
    ap.add_argument("--use_heat", action="store_true")
    ap.add_argument("--heat_gate", type=float, default=0.20)
    ap.add_argument("--heat_refine_win", type=int, default=10)
    ap.add_argument("--heat_weight", type=float, default=0.35)
    ap.add_argument("--min_weight", type=float, default=0.15)
    ap.add_argument("--hiconf_cut", type=float, default=0.6)
    args=ap.parse_args()

    meta=pd.read_csv(args.metadata)
    align = pd.read_csv(args.align_csv) if os.path.exists(args.align_csv) else pd.DataFrame()
    A = align.set_index("video").to_dict(orient="index") if not align.empty else {}

    rows=[]
    for _, r in meta.iterrows():
        vid=str(r["video"])
        H=int(r.get("height",720)); W=int(r.get("width",1280))
        frames_v=int(r.get("frames",0)); fps_v=float(r.get("fps",25.0))
        det_json=os.path.join(args.det_dir, f"{vid}.json")
        img_diag=math.hypot(W,H)

        # defaults (no incident)
        inc_det=-1; start_f=max(1,frames_v//2); ego=0
        rec="unknown"; sev="0. No Crash"
        n_bike=n_anim=n_ped=n_veh=0
        ped_hit=bike_hit=anim_hit=False
        pair_cats=set()
        before="Ego-car is driving on a normal road with no issues visible."
        reason="No incident occurs."
        pl_weight=0.6  # confident no-incident unless triggers

        if os.path.exists(det_json):
            byf, flat = load_dets(det_json)
            n_bike=unique_tracks(flat, BIKE)
            n_anim=unique_tracks(flat, ANIM)
            n_ped =unique_tracks(flat, PED)
            n_veh =unique_tracks(flat, VEH)

            # heatmap access
            hcap=None; frames_h=fps_h=0.0; method="linear"; scale=1.0; offset=0
            hrow=A.get(vid, None)
            if args.use_heat and hrow and isinstance(hrow.get("heatmap_path",""), str) and os.path.exists(hrow["heatmap_path"]):
                hcap=cv2.VideoCapture(hrow["heatmap_path"])
                frames_h=int(hrow.get("frames_heat",0)); fps_h=float(hrow.get("fps_heat",0.0))
                method=hrow.get("method","linear"); scale=float(hrow.get("scale",1.0))
                offset=int(hrow.get("offset_h_frames",0))

            def heat_score(fidx:int):
                if not hcap: return 0.0
                ih=map_frame_video_to_heat(fidx, frames_v, fps_v, frames_h, fps_h, method, scale, offset)
                heat=read_heat_frame(hcap, ih)
                if heat is None: return 0.0
                dets=byf.get(int(fidx), [])
                roi_vals=[roi_weight(heat, tuple(d["bbox_xyxy"])) for d in dets] if dets else [0.0]
                return float(0.5*heat.mean() + 0.5*np.mean(roi_vals))

            # 1) hard collisions by IoU
            accident=False; support=0; max_iou=0.0; pair_conf=0.0; cats_at_collision=set()
            for f in sorted(byf.keys()):
                dets=byf[f]; trig=False
                for i in range(len(dets)):
                    for j in range(i+1,len(dets)):
                        di,dj=dets[i],dets[j]
                        ci,cj=di["category"], dj["category"]
                        thr=args.veh_iou if (ci==VEH and cj==VEH) else args.vp_iou
                        iou=iou_xyxy(di["bbox_xyxy"], dj["bbox_xyxy"])
                        if iou>=thr:
                            if args.use_heat and heat_score(f)<args.heat_gate: continue
                            accident=True; start_f=f; cats_at_collision={ci,cj}
                            ego = int(bottom_involved(di["bbox_xyxy"], H, args.bottom_frac) or bottom_involved(dj["bbox_xyxy"], H, args.bottom_frac))
                            ped_hit = PED in cats_at_collision; bike_hit = BIKE in cats_at_collision; anim_hit = ANIM in cats_at_collision
                            max_iou=max(max_iou, iou)
                            pair_conf = max(pair_conf, 0.5*di.get("conf",0.5)+0.5*dj.get("conf",0.5))
                            trig=True; break
                    if trig: break
                if accident: break

            # 2) near-miss / approach (hazard) if no hard collision
            hazard=False; cats_hazard=set()
            if not accident:
                traj=build_trajectories(byf)
                vehicle_traj=[k for k in traj.keys() if k[0]==VEH]
                other_traj=[k for k in traj.keys() if k[0] in (VEH,PED,BIKE,ANIM)]
                best=(1e9,0.0,None,(None,None))  # (min_d, approach, f*, (keyA,keyB))
                for kA in vehicle_traj:
                    for kB in other_traj:
                        if kA==kB: continue
                        d,a,ff=min_pair_stats(traj[kA], traj[kB], fps_v, img_diag)
                        if ff is None: continue
                        # prefer strong approach with small min distance
                        score = (args.near_dist - d) + 0.5*a
                        if d<=args.near_dist and a>=args.approach_min and score > (args.near_dist - best[0]) + 0.5*best[1]:
                            best=(d,a,ff,(kA,kB))
                if best[2] is not None:
                    f=best[2]
                    if (not args.use_heat) or (heat_score(f)>=args.heat_gate*0.8):
                        hazard=True; start_f=int(f)
                        kA,kB=best[3]
                        cats_hazard={kA[0],kB[0]}
                        # ego zone if either is deep-bottom at that frame
                        ego=0
                        for d in byf.get(start_f,[]):
                            if d["category"] in cats_hazard and bottom_involved(d["bbox_xyxy"], H, args.bottom_frac*1.2):
                                ego=1; break

            # 3) refine start by heat peak just before trigger
            if (accident or hazard) and args.use_heat and hcap:
                lo=max(1,start_f-args.heat_refine_win); hi=start_f
                best_f=start_f; best_s=-1.0
                for ff in range(lo, hi+1):
                    s=heat_score(ff)
                    if s>best_s: best_s=s; best_f=ff
                start_f=int(best_f)

            # 4) finalize labels + confidence
            if accident:
                inc_det=1; pair_cats=cats_at_collision
                rec=pick_recognition(pair_cats, ego, n_ped>0, n_bike>0, n_anim>0)
                sev=crash_severity(True, ego, pair_cats, n_veh, ped_hit, bike_hit, anim_hit)
                before="Ego-car is moving forward; traffic is present ahead."
                if rec=="vehicle drives into another vehicle":
                    reason="Two vehicles collide ahead."
                elif "pedestrian" in rec: reason="A pedestrian is struck near the ego lane."
                elif "cyclist" in rec:    reason="A cyclist is struck on the road."
                elif "animal" in rec:     reason="A vehicle collides with an animal."
                else:                      reason="A collision occurs in front of the ego car."
                heat_boost=0.0
                if args.use_heat and hcap: heat_boost=min(0.3, args.heat_weight)
                c_iou=min(1.0, max_iou/0.7)
                c_sup=min(1.0, 1.0)  # single-point; we could expand but keep simple
                c_det=min(1.0, pair_conf)
                pl_weight=max(args.min_weight, 0.5*c_iou + 0.3*c_sup + 0.2*c_det + heat_boost)
            elif hazard:
                inc_det=0; pair_cats=cats_hazard
                rec=pick_recognition(pair_cats, ego, n_ped>0, n_bike>0, n_anim>0)
                sev="0. No Crash"
                before="Ego-car is driving when traffic and objects appear closer ahead."
                reason="A road user moves into the ego lane area causing a hazardous situation."
                pl_weight=max(args.min_weight, 0.55 + (0.15 if args.use_heat else 0.0))
            else:
                inc_det=-1; rec="unknown"; sev="0. No Crash"; ego=0
                before="Ego-car is driving on a normal road with no issues visible."
                reason="No incident occurs."
                pl_weight=0.6

            if hcap: hcap.release()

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
            "pl_weight": float(np.clip(pl_weight, args.min_weight, 1.0))
        })

    out=pd.DataFrame(rows, columns=REQ_COLS)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {args.out} with {len(out)} rows")

    # high-confidence subset
    out_hi = out[out["pl_weight"]>=args.hiconf_cut].copy()
    out_hi.to_csv(args.out_hiconf, index=False)
    print(f"Wrote {args.out_hiconf} with {len(out_hi)} rows (pl_weight >= {args.hiconf_cut})")

if __name__=="__main__":
    main()
