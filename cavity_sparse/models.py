from __future__ import annotations

import torch
from torch import nn


class SensorEncoder(nn.Module):
    def __init__(self, embedding: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, embedding), nn.Tanh(),
                                 nn.Linear(embedding, embedding), nn.Tanh())

    def forward(self, sensors: torch.Tensor) -> torch.Tensor:
        return self.net(sensors)


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(values.dtype)
    return (values*weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class AttentionBlock(nn.Module):
    def __init__(self, embedding: int, heads: int):
        super().__init__()
        self.attention = nn.MultiheadAttention(embedding, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embedding)
        self.ff = nn.Sequential(nn.Linear(embedding, 2*embedding), nn.Tanh(),
                                nn.Linear(2*embedding, embedding))
        self.norm2 = nn.LayerNorm(embedding)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attended, weights = self.attention(x, x, x, key_padding_mask=~mask,
                                           need_weights=True, average_attn_weights=False)
        x = self.norm1(x+attended)
        x = self.norm2(x+self.ff(x))
        return x, weights


class SparseReconstructor(nn.Module):
    """Permutation-invariant set model, with optional self-attention."""
    def __init__(self, rank: int, embedding: int = 32, kind: str = "deepsets",
                 heads: int = 2, blocks: int = 1):
        super().__init__()
        self.kind = kind
        self.encoder = SensorEncoder(embedding)
        self.blocks = nn.ModuleList([
            AttentionBlock(embedding, heads) for _ in range(blocks if kind == "attention" else 0)
        ])
        self.decoder = nn.Sequential(nn.Linear(embedding, embedding), nn.Tanh(),
                                     nn.Linear(embedding, rank))

    def forward(self, sensors: torch.Tensor, mask: torch.Tensor,
                return_attention: bool = False):
        x = self.encoder(sensors)
        weights = []
        for block in self.blocks:
            x, current = block(x, mask)
            weights.append(current)
        output = self.decoder(masked_mean(x, mask))
        return (output, weights) if return_attention else output


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

