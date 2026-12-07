"""Small PointNet classifier for vessel point clouds.

Written from scratch for AneuraFlow Model 1 (aneurysm detection).
No code is copied from PointNet/PointNet++ repositories; this is a
minimal re-implementation of the well-known idea: per-point shared MLP,
symmetric max pooling, then a small classifier head.

Input : (batch, N, 3) point clouds, xyz only.
Output: (batch,) logit, aneurysm probability via sigmoid.
"""

import torch
import torch.nn as nn


class PointNetTiny(nn.Module):
    def __init__(self, in_ch=3, dropout=0.3):
        super().__init__()
        # Per-point feature extractor (shared MLP as 1x1 convs).
        self.feat = nn.Sequential(
            nn.Conv1d(in_ch, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 256, 1), nn.BatchNorm1d(256), nn.ReLU(),
        )
        # Global shape classifier.
        self.head = nn.Sequential(
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        # x: (B, N, 3) -> (B, 3, N) for Conv1d
        x = x.transpose(2, 1)
        x = self.feat(x)                    # (B, 256, N)
        x = torch.max(x, dim=2).values      # global max pool -> (B, 256)
        return self.head(x).squeeze(1)      # (B,)
