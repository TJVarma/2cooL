# src/datasets/coool_dataset.py
import os, json, math, random
import cv2, numpy as np, pandas as pd, torch
from torch.utils.data import Dataset
from utils.heatmap_video_utils import map_frame_video_to_heat, read_heat_frame, roi_weight
from utils.label_maps import REC2IDX, SEV2IDX, CAT2IDX, DET_CATS, map_incident_detection

def _resize_norm(frames_bgr, size=224):
    # frames_bgr: list of HxWx3 BGR uint8
    imgs = []
    for f in frames_bgr:
        f = cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA)
        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        f = (f.astype(np.float32) / 255.0 - 0.5) / 0.5  # normalize to mean=0.5 std=0.5
        imgs.append(f.transpose(2,0,1))  # C,H,W
    # (C,T,H,W)
    arr = np.stack(imgs, axis=1)
    return torch.from_numpy(arr)  # float32

def _pairwise_adj(centers, thresh=0.2):
    # centers: (N,2) in [0,1], build adjacency by distance
    N = centers.shape[0]
    if N == 0:
        return torch.eye(1)
    A = np.eye(N, dtype=np.float32)
    for i in range(N):
        for j in range(N):
            if i==j: continue
            d = np.linalg.norm(centers[i]-centers[j])
            if d <= thresh: A[i,j] = 1.0
    return torch.from_numpy(A)

def _load_detections(json_path):
    if not os.path.exists(json_path): return {}
    with open(json_path, "r") as f:
        obj = json.load(f)
    by_frame = {}
    for e in obj:
        by_frame.setdefault(int(e["frame"]), []).append(e)
    return by_frame

class CooolClipDataset(Dataset):
    """
    Samples T frames per video. For each clip:
      - pixel_values: (3,T,224,224)
      - node_feats:   (N,F) where F = onehot(4) + bbox(4) + conf(1) + heat_roi(1) = 10
      - adj:          (N,N)
      - heat_stats:   (4,) mean,max,var,pct>0.6 averaged over T frames
      - labels...
    """
    def __init__(self, labels_csv, metadata_csv, align_csv, detections_dir,
                 videos_root=None, T=16, seed=0):
        self.labels = pd.read_csv(labels_csv)
        self.meta = pd.read_csv(metadata_csv)
        self.align = pd.read_csv(align_csv)
        self.det_dir = detections_dir
        self.videos_root = videos_root
        self.T = T
        self.rng = random.Random(seed)

        # join paths
        self.meta = self.meta[["video","path","fps","frames"]].rename(
            columns={"fps":"fps_video","frames":"frames_video","path":"video_path"})
        self.df = self.labels.merge(self.meta, on="video", how="inner")\
                             .merge(self.align[["video","heatmap_path","fps_heat","frames_heat","method","scale","offset_h_frames"]], on="video", how="left")
        # pre-index detections
        self.det_index = {v: os.path.join(self.det_dir, f"{v}.json") for v in self.df["video"].tolist()}

        # maps
        self.sev2idx = SEV2IDX
        self.rec2idx = REC2IDX

    def __len__(self): return len(self.df)

    def _video_cap(self, path):
        if self.videos_root and not os.path.isabs(path):
            # allow override root
            path = os.path.join(self.videos_root, os.path.basename(path))
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        return cap

    def _sample_frames(self, n_frames, start_frame=None):
        if n_frames <= 0:
            return [1]*self.T
        if start_frame is None:
            # uniform over whole video
            idxs = np.linspace(1, n_frames, num=self.T)
            return [int(round(x)) for x in idxs]
        # focus around start_frame
        half = max(1, self.T//2)
        s = max(1, start_frame - half)
        e = min(n_frames, start_frame + (self.T - half))
        idxs = np.linspace(s, e, num=self.T)
        return [int(round(x)) for x in idxs]

    def __getitem__(self, i):
        r = self.df.iloc[i]
        vcap = self._video_cap(r["video_path"])
        hcap = cv2.VideoCapture(r["heatmap_path"]) if isinstance(r["heatmap_path"], str) and os.path.exists(str(r["heatmap_path"])) else None

        frames_v = int(r["frames_video"]); fps_v = float(r["fps_video"])
        frames_h = int(r.get("frames_heat", 0)); fps_h = float(r.get("fps_heat", 0))
        method   = r.get("method", "linear"); scale = float(r.get("scale", 1.0))
        offset   = int(r.get("offset_h_frames", 0))
        start_fr = int(r.get("Incident window start frame", 1)) if "Incident window start frame" in r else None

        idxs_v = self._sample_frames(frames_v, start_fr if start_fr and start_fr>0 else None)

        # read frames + aligned heat
        frames_bgr, heat_list = [], []
        heat_stats_accum = []
        for iv in idxs_v:
            vcap.set(cv2.CAP_PROP_POS_FRAMES, max(0, iv-1))
            ok, f = vcap.read()
            if not ok: break
            frames_bgr.append(f)

            if hcap:
                ih = map_frame_video_to_heat(iv, frames_v, fps_v, frames_h, fps_h, method, scale, offset)
                heat = read_heat_frame(hcap, ih)
                if heat is None:
                    heat = np.zeros((f.shape[0], f.shape[1]), dtype=np.float32)
            else:
                heat = np.zeros((f.shape[0], f.shape[1]), dtype=np.float32)
            heat_list.append(heat)
            # global stats for this frame
            m, M, v, pct = float(heat.mean()), float(heat.max()), float(heat.var()), float((heat>0.6).mean())
            heat_stats_accum.append((m,M,v,pct))

        vcap.release()
        if hcap: hcap.release()

        if len(frames_bgr)==0:
            # fallback dummy
            frames_bgr = [np.zeros((224,224,3), np.uint8) for _ in range(self.T)]
            heat_list  = [np.zeros((224,224), np.float32) for _ in range(self.T)]
            heat_stats = np.zeros(4, np.float32)
        else:
            heat_stats = np.array(heat_stats_accum, dtype=np.float32).mean(axis=0)

        pixel_values = _resize_norm(frames_bgr)  # (3,T,224,224)

        # detections -> node features
        det_by_frame = _load_detections(self.det_index[r["video"]])
        nodes = []
        for iv, heat in zip(idxs_v, heat_list):
            dets = det_by_frame.get(int(iv), [])
            for d in dets:
                cat_idx = CAT2IDX.get(d["category"], None)
                if cat_idx is None: continue
                x1,y1,x2,y2 = d["bbox_xyxy"]
                # normalize bbox to 0..1 with original size
                H, W = heat.shape
                bx = np.array([x1/W, y1/H, x2/W, y2/H], dtype=np.float32)
                center = np.array([(bx[0]+bx[2])/2, (bx[1]+bx[3])/2], dtype=np.float32)
                w = roi_weight(heat, (x1,y1,x2,y2))
                onehot = np.zeros(len(CAT2IDX), np.float32); onehot[cat_idx]=1.0
                feat = np.concatenate([onehot, bx, [float(d["conf"])], [w]], axis=0)
                nodes.append((feat, center))
        # take up to N nodes (keep the hottest first)
        if len(nodes)==0:
            F = len(CAT2IDX)+4+1+1
            node_feats = torch.zeros(1, F)
            adj = torch.eye(1)
        else:
            # rank by heat weight
            nodes.sort(key=lambda x: x[0][-1], reverse=True)
            N = min(12, len(nodes))
            feats = np.stack([nodes[k][0] for k in range(N)], axis=0)
            centers = np.stack([nodes[k][1] for k in range(N)], axis=0)
            node_feats = torch.from_numpy(feats.astype(np.float32))
            adj = _pairwise_adj(centers, thresh=0.2)

        # labels
        y_det = map_incident_detection(r.get("Incident Detection", -1))
        y_rec = REC2IDX.get(str(r.get("Incident Recognition","unknown")), REC2IDX["unknown"])
        y_ego = int(r.get("Ego-car involved", 0))
        sev_txt = str(r.get("Crash Severity","0. No Crash"))
        y_sev = SEV2IDX.get(sev_txt, 0)
        counts = [
            float(r.get("Number of Bicyclists/Scooters", 0)),
            float(r.get("Number of animals involved", 0)),
            float(r.get("Number of pedestrians involved", 0)),
            float(r.get("Number of vehicles involved (excluding ego-car)", 0))
        ]

        sample = {
            "pixel_values": pixel_values,              # (3,T,224,224)
            "node_feats": node_feats,                  # (N,F)
            "adj": adj,                                # (N,N)
            "heat_stats": torch.from_numpy(heat_stats),# (4,)
            "y_det": torch.tensor(y_det, dtype=torch.long),
            "y_rec": torch.tensor(y_rec, dtype=torch.long),
            "y_ego": torch.tensor(y_ego, dtype=torch.float32),
            "y_sev": torch.tensor(y_sev, dtype=torch.long),
            "y_cnt": torch.tensor(counts, dtype=torch.float32),
        }
        return sample
