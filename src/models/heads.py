import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiTaskHeads(nn.Module):
    def __init__(self, in_dim: int, n_labels: int, sev_classes: int = 7):
        super().__init__()
        self.body = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        self.det = nn.Linear(512, 3)                    # Accident/Hazard/No-incident -> 3 classes
        self.rec = nn.Linear(512, n_labels)             # Incident Recognition (19)
        self.ego = nn.Linear(512, 1)                    # Ego-car involved (logit)
        self.sev = nn.Linear(512, sev_classes - 1)      # Ordinal: K-1 binary logits
        self.cnt = nn.Linear(512, 4)                    # counts: bike/animal/ped/vehicles

    def forward(self, x):
        h = self.body(x)
        return self.det(h), self.rec(h), self.ego(h), self.sev(h), self.cnt(h)

def ordinal_loss(logits: torch.Tensor, targets: torch.Tensor, K: int) -> torch.Tensor:
    """
    logits: (B, K-1)  targets: (B,) integer in [0..K-1]
    Implements cumulative link (CORN-style) BCE.
    """
    B = targets.shape[0]
    device = logits.device
    thresholds = torch.arange(K - 1, device=device).unsqueeze(0).expand(B, K - 1)
    r = (targets.unsqueeze(1) > thresholds).float()   # (B, K-1)
    return F.binary_cross_entropy_with_logits(logits, r)
