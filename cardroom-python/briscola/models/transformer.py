"""Card-token transformer: one token per card row plus one game token (globals).
Self-attention lets every card see every other (e.g. a hand card vs the card on
the table); actions are read from the card tokens, values from the game token."""
import torch
from torch import nn

from .common import CARD_FEATURES, GLOBAL_FEATURES, Heads, ValueHeads, split_obs


class CardTransformer(nn.Module):
    def __init__(self, width: int = 64, layers: int = 2, heads: int = 4, ff_mult: int = 4, dropout: float = 0.0,
                 belief: bool = False):
        super().__init__()
        self.card_in = nn.Linear(CARD_FEATURES, width)
        self.game_in = nn.Linear(GLOBAL_FEATURES, width)
        layer = nn.TransformerEncoderLayer(
            width, heads, ff_mult * width, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.action = nn.Linear(width, 1)
        self.heads = ValueHeads(width)
        self.belief = nn.Linear(width, 1) if belief else None  # per card token, like the action head

    def forward(self, obs: torch.Tensor) -> Heads:
        cards, glob = split_obs(obs)
        tokens = torch.cat([self.game_in(glob).unsqueeze(1), self.card_in(cards)], dim=1)
        h = self.norm(self.encoder(tokens))
        value, margin = self.heads(h[:, 0])
        belief = self.belief(h[:, 1:]).squeeze(-1) if self.belief is not None else None
        return Heads(self.action(h[:, 1:]).squeeze(-1), value, margin, belief)
