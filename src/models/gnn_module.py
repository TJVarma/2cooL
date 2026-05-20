import torch
import torch.nn as nn

def _norm_adj(adj: torch.Tensor) -> torch.Tensor:
    # adj: (B, N, N)
    I = torch.eye(adj.size(-1), device=adj.device).unsqueeze(0).expand_as(adj)
    A = adj + I
    D = A.sum(-1) + 1e-6
    D_inv_sqrt = torch.pow(D, -0.5)
    D_inv_sqrt = torch.diag_embed(D_inv_sqrt)                 # (B, N, N)
    return D_inv_sqrt @ A @ D_inv_sqrt

class SimpleGNN(nn.Module):
    """
    Two graph-conv layers + global max pool
    in_dim: node feature size (we use 10)
    out: output feature size (we use 256)
    """
    def __init__(self, in_dim=10, hid=128, out=256):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hid)
        self.lin2 = nn.Linear(hid, out)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (B, N, F)   adj: (B, N, N)
        A = _norm_adj(adj)
        h = self.act(A @ (x @ self.lin1.weight.t() + self.lin1.bias))    # (B,N,hid)
        h = self.act(A @ (h @ self.lin2.weight.t() + self.lin2.bias))    # (B,N,out)
        g = h.max(dim=1).values                                          # (B,out)
        return g
