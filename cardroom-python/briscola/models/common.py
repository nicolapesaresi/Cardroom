"""The network contract shared by every architecture.

Input: the flat observation from `cardroom.briscola` (40 card rows × CARD_FEATURES,
then GLOBAL_FEATURES). Output `Heads`:
  action  [B, 40]  one score per canonical card id (Q-values for DMC, policy logits for AZ);
                   illegal cards must be masked by the caller,
  value   [B, 3]   win / draw / loss logits,
  margin  [B]      final point margin / 120,
  belief  [B, 40]  (models built with `belief=True`, else None) logit that the card is in the
                   opponent's hand; meaningful for unseen cards only (see `briscola.belief`).
"""
from typing import NamedTuple

import torch
from torch import nn

from cardroom import briscola as br

N_CARDS = br.N_CARDS
CARD_FEATURES = br.CARD_FEATURES
GLOBAL_FEATURES = br.GLOBAL_FEATURES
OBS_SIZE = br.OBS_SIZE


class Heads(NamedTuple):
    action: torch.Tensor
    value: torch.Tensor
    margin: torch.Tensor
    belief: torch.Tensor | None = None


def split_obs(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[B, OBS_SIZE] → cards [B, 40, CARD_FEATURES], globals [B, GLOBAL_FEATURES]."""
    b = obs.shape[0]
    cards = obs[:, : N_CARDS * CARD_FEATURES].reshape(b, N_CARDS, CARD_FEATURES)
    return cards, obs[:, N_CARDS * CARD_FEATURES :]


def mlp(sizes: list[int], last_activation: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2 or last_activation:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


class ResBlock(nn.Module):
    """Pre-norm residual MLP block."""

    def __init__(self, width: int, hidden: int | None = None):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, hidden or width), nn.GELU(), nn.Linear(hidden or width, width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ValueHeads(nn.Module):
    """W/D/L logits and margin from a pooled game representation."""

    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.value = nn.Linear(width, 3)
        self.margin = nn.Linear(width, 1)

    def forward(self, pooled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.norm(pooled)
        return self.value(h), self.margin(h).squeeze(-1)


def masked(scores: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    """Illegal cards set to −inf."""
    return scores.masked_fill(~legal, float("-inf"))
