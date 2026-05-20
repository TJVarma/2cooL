# src/train/train_multitask.py
import argparse, time, torch, torch.nn as nn
from torch.utils.data import DataLoader
from models.video_backbones import VideoEncoder
from models.gnn_module import SimpleGNN
from models.heads import MultiTaskHeads, ordinal_loss
from datasets.incident_dataset import CooolClipDataset

def collate(batch):
    B = len(batch)
    px = torch.stack([b["pixel_values"] for b in batch], dim=0)          # (B,C,T,H,W)
    heat_stats = torch.stack([b["heat_stats"] for b in batch], dim=0)    # (B,4)
    maxN = max(b["node_feats"].shape[0] for b in batch)
    F = batch[0]["node_feats"].shape[1]
    nodes = torch.zeros(B, maxN, F); adj = torch.zeros(B, maxN, maxN)
    for i,b in enumerate(batch):
        n = b["node_feats"].shape[0]
        nodes[i,:n] = b["node_feats"]; adj[i,:n,:n] = b["adj"]
    y_det = torch.stack([b["y_det"] for b in batch])
    y_rec = torch.stack([b["y_rec"] for b in batch])
    y_ego = torch.stack([b["y_ego"] for b in batch])
    y_sev = torch.stack([b["y_sev"] for b in batch])
    y_cnt = torch.stack([b["y_cnt"] for b in batch])
    return px, nodes, adj, heat_stats, y_det, y_rec, y_ego, y_sev, y_cnt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels_train.csv")
    ap.add_argument("--metadata", default="data/metadata.csv")
    ap.add_argument("--align", default="data/heatmap_align.csv")
    ap.add_argument("--detections", default="data/detections")
    ap.add_argument("--videos_root", default="", help="optional override, e.g., data_raw/videos")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--T", type=int, default=16, help="frames per clip")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=0, help="stop after N optimizer steps (0=full epoch)")
    ap.add_argument("--amp", action="store_true", help="use torch.cuda.amp mixed precision")
    args = ap.parse_args()

    # dataset / loader
    ds = CooolClipDataset(
        labels_csv=args.labels, metadata_csv=args.metadata, align_csv=args.align,
        detections_dir=args.detections, videos_root=(args.videos_root or None), T=args.T
    )
    dl = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=(args.num_workers > 0), collate_fn=collate
    )

    # models
    enc = VideoEncoder(out_dim=768).to(args.device)
    gnn = SimpleGNN(in_dim=10, hid=128, out=256).to(args.device)
    heads = MultiTaskHeads(in_dim=768+256+4, n_labels=19, sev_classes=7).to(args.device)

    params = list(enc.parameters())+list(gnn.parameters())+list(heads.parameters())
    opt = torch.optim.AdamW(params, lr=3e-4)
    ce = nn.CrossEntropyLoss(); bce = nn.BCEWithLogitsLoss(); sevK = 7

    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    enc.train(); gnn.train(); heads.train()
    print(f"Dataset size: {len(ds)} | batch={args.batch_size} | T={args.T} | workers={args.num_workers} | AMP={args.amp}")

    for ep in range(args.epochs):
        step0 = 0
        tick = time.time()
        for step, (px, nodes, adj, heat_stats, y_det, y_rec, y_ego, y_sev, y_cnt) in enumerate(dl, start=1):
            px = px.to(args.device, non_blocking=True)
            nodes, adj = nodes.to(args.device, non_blocking=True), adj.to(args.device, non_blocking=True)
            heat_stats = heat_stats.to(args.device, non_blocking=True)
            y_det = y_det.to(args.device); y_rec = y_rec.to(args.device)
            y_ego = y_ego.to(args.device); y_sev = y_sev.to(args.device); y_cnt = y_cnt.to(args.device)

            with torch.cuda.amp.autocast(enabled=args.amp):
                vfeat = enc(px)                 # (B,768)
                gfeat = gnn(nodes, adj)         # (B,256)
                fused = torch.cat([vfeat, gfeat, heat_stats], dim=-1)
                det, rec, ego, sev, cnt = heads(fused)
                loss = (ce(det, y_det) + ce(rec, y_rec) + bce(ego.squeeze(-1), y_ego)
                        + ordinal_loss(sev, y_sev, sevK) + nn.SmoothL1Loss()(cnt, y_cnt))

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            if step % 10 == 0:
                dt = time.time() - tick
                steps_per_s = 10.0 / max(dt, 1e-6)
                print(f"epoch {ep} step {step} | loss {loss.item():.4f} | {steps_per_s:.2f} steps/s")
                tick = time.time()

            if args.max_steps and step >= args.max_steps:
                print(f"Reached max_steps={args.max_steps}; stopping early.")
                return

if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    main()
