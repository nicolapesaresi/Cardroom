"""Residual MLP over the flattened observation: no structural prior at all."""
import torch
from torch import nn

from .common import N_CARDS, OBS_SIZE, Heads, ResBlock, ValueHeads


class ResMLP(nn.Module):
    def __init__(self, width: int = 256, blocks: int = 2, belief: bool = False):
        super().__init__()
        self.inp = nn.Linear(OBS_SIZE, width)
        self.blocks = nn.Sequential(*[ResBlock(width, 2 * width) for _ in range(blocks)])
        self.norm = nn.LayerNorm(width)
        self.action = nn.Linear(width, N_CARDS)
        self.heads = ValueHeads(width)
        self.belief = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, N_CARDS)) if belief else None

    def forward(self, obs: torch.Tensor) -> Heads:
        h = self.blocks(self.inp(obs))
        value, margin = self.heads(h)
        belief = self.belief(h) if self.belief is not None else None
        return Heads(self.action(self.norm(h)), value, margin, belief)
