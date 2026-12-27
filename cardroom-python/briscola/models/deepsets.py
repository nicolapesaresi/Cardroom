"""DeepSets over the 40 card rows: per-card encoder φ, symmetric pooling, then a
per-card action head that sees its own embedding and the pooled game context.
Card identity comes only from the face/suit/points features, so the same weights
score every card."""
import torch
from torch import nn

from .common import CARD_FEATURES, GLOBAL_FEATURES, Heads, ResBlock, ValueHeads, mlp, split_obs


class DeepSets(nn.Module):
    def __init__(self, width: int = 128, phi_blocks: int = 2, rho_blocks: int = 2, belief: bool = False):
        super().__init__()
        self.phi_in = nn.Linear(CARD_FEATURES + GLOBAL_FEATURES, width)
        self.phi = nn.Sequential(*[ResBlock(width, 2 * width) for _ in range(phi_blocks)])
        self.rho_in = nn.Linear(2 * width + GLOBAL_FEATURES, width)
        self.rho = nn.Sequential(*[ResBlock(width, 2 * width) for _ in range(rho_blocks)])
        self.action = nn.Sequential(nn.LayerNorm(2 * width), mlp([2 * width, width, 1]))
        self.heads = ValueHeads(width)
        self.belief = nn.Sequential(nn.LayerNorm(2 * width), mlp([2 * width, width, 1])) if belief else None

    def forward(self, obs: torch.Tensor) -> Heads:
        cards, glob = split_obs(obs)
        n = cards.shape[1]
        x = torch.cat([cards, glob.unsqueeze(1).expand(-1, n, -1)], dim=-1)
        e = self.phi(self.phi_in(x))  # [B, 40, W]
        pooled = torch.cat([e.mean(dim=1), e.amax(dim=1), glob], dim=-1)
        ctx = self.rho(self.rho_in(pooled))  # [B, W]
        per_card = torch.cat([e, ctx.unsqueeze(1).expand(-1, n, -1)], dim=-1)
        value, margin = self.heads(ctx)
        belief = self.belief(per_card).squeeze(-1) if self.belief is not None else None
        return Heads(self.action(per_card).squeeze(-1), value, margin, belief)
