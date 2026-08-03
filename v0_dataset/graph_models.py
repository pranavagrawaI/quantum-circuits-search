from __future__ import annotations

import math

import torch
from torch import nn

from v0_dataset.graph_data import UNREACHABLE_SPD_BUCKET


class GraphormerLayer(nn.Module):
    def __init__(self, hidden_dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        self.heads = int(heads)
        self.head_dim = int(hidden_dim // heads)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, spd_bias: torch.Tensor
    ) -> torch.Tensor:
        residual = x
        h = self.norm1(x)
        batch, nodes, hidden = h.shape
        qkv = self.qkv(h).view(batch, nodes, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn + spd_bias.permute(0, 3, 1, 2)
        attn = attn.masked_fill(~mask[:, None, None, :], torch.finfo(attn.dtype).min)
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)
        h = torch.matmul(attn, v).transpose(1, 2).contiguous().view(batch, nodes, hidden)
        x = residual + self.dropout(self.out(h))
        x = x * mask[:, :, None].to(dtype=x.dtype)
        x = x + self.dropout(self.mlp(self.norm2(x))) * mask[:, :, None].to(dtype=x.dtype)
        return x * mask[:, :, None].to(dtype=x.dtype)


class DenseGraphormerEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        layers: int = 3,
        heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.spd_bias = nn.Embedding(UNREACHABLE_SPD_BUCKET + 1, heads)
        self.layers = nn.ModuleList(
            [GraphormerLayer(hidden_dim, heads, dropout) for _ in range(int(layers))]
        )
        self.score_head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, spd: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x) * mask[:, :, None].to(dtype=x.dtype)
        spd = spd.clamp(min=0, max=UNREACHABLE_SPD_BUCKET)
        bias = self.spd_bias(spd)
        for layer in self.layers:
            h = layer(h, mask, bias)

        mask_f = mask[:, :, None].to(dtype=h.dtype)
        count = mask_f.sum(dim=1).clamp(min=1.0)
        mean_pool = (h * mask_f).sum(dim=1) / count
        max_pool = h.masked_fill(~mask[:, :, None], torch.finfo(h.dtype).min).max(dim=1).values
        return self.score_head(torch.cat([mean_pool, max_pool], dim=1)).squeeze(-1)


class SiameseGraphRanker(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        layers: int = 3,
        heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = DenseGraphormerEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            layers=layers,
            heads=heads,
            dropout=dropout,
        )

    def score_graph(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.encoder(batch["x"], batch["spd"], batch["mask"])

    def forward(
        self, left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        return self.score_graph(left) - self.score_graph(right)
