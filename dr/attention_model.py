"""Compact lesion-conditioned reliability heads. The grader is never updated."""
import torch
from torch import nn

GRID = 8
TILES = GRID ** 2
LESIONS = ("ma", "haemorrhage", "hard_exudate", "soft_exudate", "vessel")
ARMS = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "heatmap", "image")


class Interaction(nn.Module):
    """Identical learned projections in the regional MLP and attention arms."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.residual = nn.LayerNorm(width)
        self.output_norm = nn.LayerNorm(width)
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(2 * width, width))
        self.dropout = nn.Dropout(dropout)
        self.heads = heads

    def forward(self, b, d, allowed, attention):
        q, k, v = self.q(b), self.k(d), self.v(d)
        if attention:
            def heads(x):
                return x.reshape(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)
            q, k, v = map(heads, (q, k, v))
            logits = (q @ k.transpose(-1, -2)).float() / q.shape[-1] ** .5
            weights = logits.masked_fill(~allowed[:, None], -torch.inf).softmax(-1)
            message = (self.dropout(weights).to(v.dtype) @ v).transpose(1, 2).flatten(2)
        else:
            k, v = k.repeat(1, len(LESIONS), 1), v.repeat(1, len(LESIONS), 1)
            message = torch.nn.functional.gelu(q + k) * v
        b = self.residual(b + self.dropout(self.output(message)))
        return self.output_norm(b + self.dropout(self.ff(b)))


class Reliability(nn.Module):
    def __init__(self, biomarker, degradation, global_dim, condition_dim, arm,
                 width=64, heads=4, layers=1, dropout=.1, radius=1):
        super().__init__()
        if arm not in ARMS[5:] or width % heads or layers not in (1, 2):
            raise ValueError("Invalid spatial reliability arm or dimensions")
        self.arm = arm
        self.biomarker = nn.Linear(biomarker, width)
        self.degradation = nn.Linear(degradation, width)
        self.type_embedding = nn.Embedding(len(LESIONS), width)
        self.position = nn.Embedding(TILES, width)
        self.interaction = nn.ModuleList(Interaction(width, heads, dropout) for _ in range(layers))
        self.retention = nn.Linear(width, 1)
        self.condition = nn.Linear(condition_dim, width)
        self.pool = nn.Linear(width, 1)
        self.global_encoder = nn.Sequential(nn.Linear(global_dim, width), nn.LayerNorm(width), nn.GELU())
        self.risk = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, 2))
        indices = torch.arange(TILES)
        grid = torch.stack((indices // GRID, indices % GRID), dim=-1)
        nearby = (grid[:, None] - grid[None, :]).abs().amax(-1) <= radius
        self.register_buffer("nearby", nearby, persistent=False)

    def forward(self, biomarker, degradation, field, global_features, condition):
        valid = field > 0
        if self.arm == "J":
            # Reverse the in-field tiles only: preserve the field mask and feature marginals.
            ids = torch.arange(TILES, device=field.device).expand_as(valid)
            reverse = torch.where(valid, -ids, TILES + ids).argsort(dim=1)
            rank = valid.long().cumsum(dim=1).sub(1).clamp_min(0)
            permutation = torch.where(valid, reverse.gather(1, rank), ids)
            degradation = degradation.gather(1, permutation[..., None].expand_as(degradation))
        if self.arm == "heatmap":
            biomarker = torch.cat((biomarker[..., :4], torch.zeros_like(biomarker[..., 4:])), dim=-1)
            degradation = torch.zeros_like(degradation)
        elif self.arm == "image":
            biomarker = torch.zeros_like(biomarker)
        position = self.position.weight
        b = self.biomarker(biomarker) + position[None, None] + self.type_embedding.weight[None, :, None]
        d = self.degradation(degradation) + position
        b = b.flatten(1, 2)
        allowed = self.nearby[None] & valid[:, None, :]
        # Empty neighbourhoods are numerically safe; out-of-field queries never pool.
        eye = torch.eye(TILES, dtype=torch.bool, device=field.device)
        allowed = (allowed | (~allowed.any(-1, keepdim=True) & eye)).repeat(1, len(LESIONS), 1)
        for block in self.interaction:
            b = block(b, d, allowed, self.arm != "F")
        retention = self.retention(b).reshape(-1, len(LESIONS), TILES)
        pool_features = b
        if self.arm in ("I", "J", "heatmap", "image"):
            pool_features = pool_features + self.condition(condition)[:, None]
        support = valid.repeat(1, len(LESIONS))
        logits = self.pool(torch.tanh(pool_features)).squeeze(-1).float()
        weights = logits.masked_fill(~support, -1e9).softmax(-1) * support
        pooled = (weights[..., None] * b).sum(1)
        return self.risk(torch.cat((pooled, self.global_encoder(global_features)), dim=-1)), retention
