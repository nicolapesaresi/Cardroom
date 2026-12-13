"""Non-trump suit permutations (6×) as on-device gathers.

The index tables are derived from the Rust `permute_suits` (the encoding contract),
by permuting probe arrays whose values are their own positions, so the two can't
drift apart."""
import numpy as np
import torch

from cardroom import briscola as br

PERMUTATIONS = [tuple(p) for p in br.NON_TRUMP_PERMUTATIONS]


def _tables() -> tuple[np.ndarray, np.ndarray]:
    obs_src, card_dst = [], []
    probe_obs = np.arange(br.OBS_SIZE, dtype=np.float32)[None]  # exact in f32 (< 2^24)
    probe_cards = np.arange(br.N_CARDS, dtype=np.int64)
    for p in PERMUTATIONS:
        obs, _, cards, _ = br.permute_suits(p, obs=probe_obs, cards=probe_cards)
        obs_src.append(obs[0].astype(np.int64))  # new obs[j] = old obs[obs_src[j]]
        card_dst.append(cards)  # old card id → new card id
    return np.stack(obs_src), np.stack(card_dst)


OBS_SRC, CARD_DST = _tables()
# new per-card column j takes old column CARD_SRC[j]
CARD_SRC = np.argsort(CARD_DST, axis=1)


class SuitAugmenter:
    """Applies one random permutation per row to (obs, legal, action) batches."""

    def __init__(self, device: torch.device):
        self.obs_src = torch.as_tensor(OBS_SRC, device=device)
        self.card_src = torch.as_tensor(CARD_SRC, device=device)
        self.card_dst = torch.as_tensor(CARD_DST, device=device)

    def __call__(
        self, obs: torch.Tensor, legal: torch.Tensor, action: torch.Tensor, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k = self.draw(obs, generator)
        return self.obs(obs, k), self.cards(legal, k), self.card_dst[k, action]

    def draw(self, obs: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """One random permutation index per row."""
        return torch.randint(len(PERMUTATIONS), (obs.shape[0],), device=obs.device, generator=generator)

    def obs(self, obs: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return torch.gather(obs, 1, self.obs_src[k])

    def cards(self, per_card: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Per-card columns [B, 40] (legal mask, policy target, ...) relabelled."""
        return torch.gather(per_card, 1, self.card_src[k])
