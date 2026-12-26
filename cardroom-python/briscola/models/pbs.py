"""ReBeL's value network: the value of every hand of both players in a public belief state.

Contract read by the Rust search (`briscola::nn::pbs_net`), taken after a trick and before
the draw. The player who leads next comes first, then the other.

Hands of one or two cards have fixed ids over canonical card ids: 40 single cards, then the
780 pairs. A call names the `H` hands it is about (`hands`), so late tricks only pay for the
hands still possible; leaving out hands of weight 0 does not change the other values.

Inputs: `public` [B, PUBLIC_SIZE]: unplayed cards (40), face-up trump (40), points of both
/ 120, deck / 40, hand size / 2; `ranges` [B, 2 H]: each player's range, summing to 1;
`hands` [H] int64, shared by the batch.
Output `values` [B, 4 H]: expected result per hand, expected margin / 120 per hand, for each
player, from that player's view.
"""
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .common import ResBlock

CUT_HANDS = 40 + 780
PUBLIC_SIZE = 2 * 40 + 4


def _hand_id(cards: list[int]) -> int:
    if len(cards) == 1:
        return cards[0]
    lo, hi = sorted(cards)
    return 40 + hi * (hi - 1) // 2 + lo


def suit_permutations() -> tuple[np.ndarray, np.ndarray]:
    """For each of the 6 orderings of the non-trump suits: where every hand id goes
    ([6, CUT_HANDS]) and where every card goes ([6, 40])."""
    from cardroom import briscola as br

    hands, cards = [], []
    for perm in br.NON_TRUMP_PERMUTATIONS:
        card = np.array([perm[c // 10] * 10 + c % 10 for c in range(40)])
        one = [card[c] for c in range(40)]
        two = [_hand_id([card[lo], card[hi]]) for hi in range(40) for lo in range(hi)]
        hands.append(np.array(one + two))
        cards.append(card)
    return np.stack(hands), np.stack(cards)


class SuitAugmenter:
    """Relabels the non-trump suits of PBS examples (one random ordering per example):
    public card features and every [..., CUT_HANDS] tensor."""

    def __init__(self, device: torch.device):
        hands, cards = suit_permutations()
        # gather indices: new[..., i] = old[..., inverse[i]]
        self.hands = torch.from_numpy(np.argsort(hands, axis=1)).to(device)
        cards = np.argsort(cards, axis=1)
        public = np.tile(np.arange(PUBLIC_SIZE), (6, 1))
        public[:, :40], public[:, 40:80] = cards, cards + 40
        self.public = torch.from_numpy(public).to(device)

    def __call__(self, gen: torch.Generator, public: torch.Tensor, *by_hand: torch.Tensor):
        k = torch.randint(6, (public.shape[0],), device=public.device, generator=gen)
        out = [public.gather(1, self.public[k])]
        for x in by_hand:  # [B, ..., CUT_HANDS]
            idx = self.hands[k].view(-1, *[1] * (x.dim() - 2), CUT_HANDS).expand_as(x)
            out.append(x.gather(-1, idx))
        return out


def hand_cards() -> torch.Tensor:
    """[CUT_HANDS, 2] cards of every hand id (40 = no card), in Rust's HandTable order."""
    cards = torch.full((CUT_HANDS, 2), 40)
    cards[:40, 0] = torch.arange(40)
    pairs = [(lo, hi) for hi in range(40) for lo in range(hi)]
    cards[40:] = torch.tensor(pairs)
    return cards


class PbsValueNet(nn.Module):
    """Value of a public belief state for every possible hand of both players.

    A hand's input and output vectors are built from its cards (sum of card embeddings
    through a small MLP), so what is learned about a card carries over to every hand that
    holds it. Trunk: public features + range-weighted hand vectors → residual MLP.
    Output [B, 4H]: result and margin for the first player's hands, then the other's.
    """

    def __init__(self, width: int = 256, blocks: int = 2):
        super().__init__()
        self.width = width
        self.register_buffer("cards", hand_cards(), persistent=False)
        self.card = nn.Parameter(torch.randn(3, 41, width) / width**0.5)  # in: first, other; out
        with torch.no_grad():
            self.card[:, 40] = 0
        self.phi_in = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.phi_out = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 5 * width))
        self.public = nn.Linear(PUBLIC_SIZE, width)
        self.blocks = nn.Sequential(*[ResBlock(width, 2 * width) for _ in range(blocks)])
        self.norm = nn.LayerNorm(width)
        with torch.no_grad():  # values start near 0: the first generation's targets come from here
            self.phi_out[-1].weight.mul_(0.01)
            self.phi_out[-1].bias.zero_()

    def hand_tables(self, hands: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-hand input [2, H, w], output [4, H, w] and bias [4, H]."""
        emb = self.card[:, self.cards[hands]].sum(2)  # [3, H, w]
        h_in = self.phi_in(emb[:2])
        out = self.phi_out(emb[2]).view(len(hands), 5, self.width).transpose(0, 1)  # [5, H, w]
        return h_in, out[:4], out[4, :, :4].t()

    def trunk(self, public: torch.Tensor, ranges: torch.Tensor, h_in: torch.Tensor) -> torch.Tensor:
        h = self.public(public) + ranges @ h_in.reshape(-1, self.width)
        return self.norm(self.blocks(h))

    def forward(self, public: torch.Tensor, ranges: torch.Tensor, hands: torch.Tensor) -> torch.Tensor:
        h_in, out, bias = self.hand_tables(hands)
        return self.trunk(public, ranges, h_in) @ out.reshape(-1, self.width).t() + bias.reshape(-1)


class _Baked(nn.Module):
    """The same network with its hand vectors precomputed for all hands (for export:
    a table lookup per call instead of the card MLPs)."""

    def __init__(self, net: PbsValueNet):
        super().__init__()
        self.net = net
        with torch.no_grad():
            h_in, out, bias = net.hand_tables(torch.arange(CUT_HANDS))
        self.h_in, self.out, self.bias = h_in.clone(), out.clone(), bias.clone()

    def forward(self, public: torch.Tensor, ranges: torch.Tensor, hands: torch.Tensor) -> torch.Tensor:
        w = self.net.width
        h = self.net.trunk(public, ranges, self.h_in.index_select(1, hands))
        out = self.out.index_select(1, hands).reshape(-1, w)
        return h @ out.t() + self.bias.index_select(1, hands).reshape(-1)


def export_pbs(model: nn.Module, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = (torch.zeros(2, PUBLIC_SIZE), torch.zeros(2, 2 * 5), torch.arange(5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            _Baked(model.cpu().eval()) if isinstance(model, PbsValueNet) else model.cpu().eval(), dummy, str(path), input_names=["public", "ranges", "hands"], output_names=["values"],
            dynamic_axes={"public": {0: "B"}, "ranges": {0: "B", 1: "H2"}, "hands": {0: "H"}, "values": {0: "B", 1: "H4"}},
            opset_version=17, dynamo=False,
        )
    return path
