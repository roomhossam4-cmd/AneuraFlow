"""Mini PointNet++ (single-scale grouping) written from scratch in pure
PyTorch - no custom CUDA ops, so it also runs on CPU (slowly; prefer
Colab GPU for this one).

Pipeline: two set-abstraction levels. Each level picks centroids with
farthest point sampling, gathers the k nearest neighbors of each
centroid, runs a shared mini-PointNet on every neighborhood, and keeps
the max-pooled feature. A final global level reads the whole shape.

Input : (batch, N, 3)
Output: (batch,) logit
"""

import torch
import torch.nn as nn


def farthest_point_sample(xyz, m):
    """xyz: (B, N, 3) -> indices (B, m) of well-spread points."""
    B, N, _ = xyz.shape
    idx = torch.zeros(B, m, dtype=torch.long, device=xyz.device)
    dist = torch.full((B, N), 1e10, device=xyz.device)
    start = torch.zeros(B, dtype=torch.long, device=xyz.device)
    batch = torch.arange(B)
    for i in range(m):
        idx[:, i] = start
        c = xyz[batch, start]                          # (B, 3)
        d = ((xyz - c[:, None, :]) ** 2).sum(-1)       # (B, N)
        dist = torch.minimum(dist, d)
        start = dist.argmax(dim=1)
    return idx


def gather(x, idx):
    """x: (B, N, C), idx: (B, M) or (B, M, k) -> gathered values."""
    B, N, C = x.shape
    shape = idx.shape + (C,)
    return torch.gather(
        x, 1, idx.reshape(B, -1, 1).expand(-1, -1, C)
    ).reshape(shape)


class SetAbstraction(nn.Module):
    def __init__(self, n_centroid, k, in_ch, channels):
        super().__init__()
        self.n_centroid = n_centroid
        self.k = k
        layers = []
        prev = in_ch + 3  # local xyz + features
        for c in channels:
            layers += [nn.Conv2d(prev, c, 1), nn.BatchNorm2d(c), nn.ReLU()]
            prev = c
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz, feat):
        B = xyz.shape[0]
        cidx = farthest_point_sample(xyz, self.n_centroid)      # (B, M)
        cent = gather(xyz, cidx)                                # (B, M, 3)
        d = ((xyz[:, None, :, :] - cent[:, :, None, :]) ** 2).sum(-1)  # (B, M, N)
        knn = d.topk(self.k, dim=2, largest=False).indices      # (B, M, k)
        local_xyz = gather(xyz, knn) - cent[:, :, None, :]      # (B, M, k, 3)
        if feat is not None:
            f = gather(feat, knn)                               # (B, M, k, C)
            x = torch.cat([local_xyz, f], dim=3)
        else:
            x = local_xyz
        x = x.permute(0, 3, 1, 2)                               # (B, C, M, k)
        x = self.mlp(x)
        x = x.max(dim=3).values                                 # (B, C', M)
        return cent, x.permute(0, 2, 1)                         # new xyz, new feat


class PointNet2Tiny(nn.Module):
    def __init__(self, in_ch=3, dropout=0.3):
        super().__init__()
        self.extra = in_ch - 3  # extra per-point features (e.g. normals)
        self.sa1 = SetAbstraction(256, 32, self.extra, [64, 64, 128])
        self.sa2 = SetAbstraction(64, 32, 128, [128, 128, 256])
        self.global_mlp = nn.Sequential(
            nn.Conv1d(256, 512, 1), nn.BatchNorm1d(512), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        xyz = x[:, :, :3]
        feat0 = x[:, :, 3:] if self.extra > 0 else None
        xyz, feat = self.sa1(xyz, feat0)       # (B, 256, 3), (B, 256, 128)
        xyz, feat = self.sa2(xyz, feat)          # (B, 64, 3), (B, 64, 256)
        g = self.global_mlp(feat.transpose(2, 1)).max(dim=2).values  # (B, 512)
        return self.head(g).squeeze(1)
