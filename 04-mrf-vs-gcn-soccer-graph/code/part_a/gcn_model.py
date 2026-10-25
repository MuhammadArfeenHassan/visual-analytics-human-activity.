"""
gcn_model.py - GCN classifier on the COCO skeleton graph
========================================================
Method (existing, published):
  Graph Convolutional Network, Kipf & Welling, "Semi-Supervised
  Classification with Graph Convolutional Networks", ICLR 2017.
  One layer:  H' = ReLU( D^-1/2 (A + I) D^-1/2  H  W )
  i.e. every joint averages its own features with those of the joints it is
  connected to by a bone, then a shared linear map is applied. Stacking 3
  layers lets information travel 3 bones (e.g. wrist -> elbow -> shoulder
  -> hip). Skeleton-based GCNs for human pose/action follow the same idea
  (ST-GCN, Yan, Xiong & Lin, AAAI 2018).
Implementation: PyTorch Geometric (Fey & Lenssen 2019), GCNConv layers +
global mean pooling + linear classifier (graph-level classification).

Graph: 17 COCO joints, edges = standard COCO skeleton (both directions).
Node features: normalised (x, y) and the keypoint confidence.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool

from skeleton import COCO_EDGES, mirror, normalise

EDGE_INDEX = torch.tensor([[a for a, b in COCO_EDGES] + [b for a, b in COCO_EDGES],
                           [b for a, b in COCO_EDGES] + [a for a, b in COCO_EDGES]],
                          dtype=torch.long)


class SkeletonGCN(nn.Module):
    def __init__(self, n_classes, in_dim=3, hidden=64, dropout=0.3):
        super().__init__()
        self.c1 = GCNConv(in_dim, hidden)
        self.c2 = GCNConv(hidden, hidden)
        self.c3 = GCNConv(hidden, hidden)
        self.drop = dropout
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x, edge_index, batch):
        x = F.relu(self.c1(x, edge_index))
        x = F.dropout(x, self.drop, self.training)
        x = F.relu(self.c2(x, edge_index))
        x = F.dropout(x, self.drop, self.training)
        x = F.relu(self.c3(x, edge_index))
        return self.head(global_mean_pool(x, batch))


def _batch(X):
    """Stack B skeletons (B x 17 x 3) into one disconnected PyG graph."""
    B, N, _ = X.shape
    x = torch.as_tensor(X.reshape(B * N, -1), dtype=torch.float32)
    ei = torch.cat([EDGE_INDEX + b * N for b in range(B)], 1)
    batch = torch.arange(B).repeat_interleave(N)
    return x, ei, batch


def _augment(X, rng):
    """Random mirror, small rotation (+-10 deg), scale (0.9-1.1) and jitter."""
    out = X.copy()
    for i in range(len(out)):
        if rng.random() < 0.5:
            out[i] = mirror(out[i])
        a = np.radians(rng.uniform(-10, 10))
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        out[i, :, :2] = out[i, :, :2] @ R.T * rng.uniform(0.9, 1.1)
        out[i, :, :2] += rng.normal(0, 0.01, out[i, :, :2].shape)
    return out


class GCNClassifier:
    def __init__(self, n_classes, epochs=300, lr=0.01, seed=0):
        self.n_classes, self.epochs, self.lr, self.seed = n_classes, epochs, lr, seed

    def fit(self, kps, labels):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        X = np.stack([normalise(k) for k in kps])
        y = torch.as_tensor(labels, dtype=torch.long)
        self.model = SkeletonGCN(self.n_classes)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=5e-4)
        self.model.train()
        for ep in range(self.epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), 64):            # mini-batches of 64 skeletons
                idx = perm[s:s + 64]
                x, ei, b = _batch(_augment(X[idx], rng))
                loss = F.cross_entropy(self.model(x, ei, b), y[idx])
                opt.zero_grad(); loss.backward(); opt.step()
        self.model.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, kps):
        X = np.stack([normalise(k) for k in kps])
        x, ei, b = _batch(X)
        return F.softmax(self.model(x, ei, b), 1).numpy()

    def predict(self, kps):
        return self.predict_proba(kps).argmax(1)

    def joint_saliency(self, kp, cls):
        """|d logit_cls / d node features| per joint: which joints drove the decision."""
        X = normalise(kp)[None]
        x, ei, b = _batch(X)
        x.requires_grad_(True)
        logit = self.model(x, ei, b)[0, cls]
        logit.backward()
        return x.grad[:, :2].norm(dim=1).numpy()
