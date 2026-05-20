import torch
import torch.nn as nn
import torchvision.models as tvm

class VideoEncoder(nn.Module):
    """
    Light video encoder: run a 2D backbone per-frame, then temporal pool.
    Input:  pixel_values (B, C, T, H, W)  in [-1,1] (already normalized by dataset)
    Output: video feature (B, out_dim)
    """
    def __init__(self, out_dim: int = 768, backbone: str = "resnet18", pretrained: bool = False, pool: str = "mean"):
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        if backbone == "resnet18":
            m = tvm.resnet18(weights=weights)
        elif backbone == "resnet34":
            m = tvm.resnet34(weights=weights)
        else:
            m = tvm.resnet18(weights=weights)  # fallback

        feat_dim = m.fc.in_features
        m.fc = nn.Identity()
        self.backbone = m
        self.proj = nn.Linear(feat_dim, out_dim) if out_dim and out_dim != feat_dim else nn.Identity()
        self.pool = pool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, H, W)
        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)  # (B*T, C, H, W)
        f = self.backbone(x)                                   # (B*T, feat_dim)
        f = self.proj(f)                                       # (B*T, out_dim)
        f = f.reshape(B, T, -1)                                # (B, T, out_dim)
        return f.mean(1) if self.pool == "mean" else f.max(1).values
