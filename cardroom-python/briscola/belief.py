"""Beliefs over the opponent's hand: per-card marginals P(card in opponent's hand).

Only *unseen* cards are uncertain: cards known to be in the opponent's hand (e.g. the
face-up trump it drew) are certain, every other card is certainly not there. So the
loss and every metric are over unseen cards only, and the soft size penalty asks the
unseen probabilities to sum to the number of opponent cards the decider can't see.

The baseline every model must beat is the uniform guess p = hidden / unseen, the
belief that plain ISMCTS samples from.
"""
import torch
import torch.nn.functional as F

from cardroom import briscola as br

LOC_OPP_KNOWN, LOC_UNSEEN = 1, 3
# phases by trick (ply // 2): early, middle, late (the deck is empty from trick 17 on,
# when nothing is hidden any more)
PHASES = {"early": (0, 6), "mid": (6, 12), "late": (12, 17)}


def unseen_mask(obs: torch.Tensor) -> torch.Tensor:
    """[B, OBS_SIZE] → [B, 40] bool: cards whose location the decider doesn't know."""
    return obs[:, : br.N_CARDS * br.CARD_FEATURES].reshape(-1, br.N_CARDS, br.CARD_FEATURES)[:, :, LOC_UNSEEN] > 0.5


def uniform_probs(unseen: torch.Tensor, opp_hand: torch.Tensor) -> torch.Tensor:
    """p = hidden / unseen on unseen cards (the hidden count is public information)."""
    hidden = (opp_hand & unseen).sum(1, keepdim=True).float()
    return (hidden / unseen.sum(1, keepdim=True).clamp_min(1)).expand_as(unseen) * unseen


def losses(logits: torch.Tensor, obs: torch.Tensor, opp_hand: torch.Tensor, size_weight: float = 0.1) -> dict[str, torch.Tensor]:
    """BCE per unseen card (mean over unseen cards in the batch) and the size penalty
    (squared error of Σ p over unseen cards vs the hidden count, mean over rows)."""
    unseen = unseen_mask(obs)
    target = opp_hand.float()
    bce = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
    n = unseen.sum().clamp_min(1)
    bce = (bce * unseen).sum() / n
    p = torch.sigmoid(logits.float()) * unseen
    hidden = (opp_hand & unseen).sum(1).float()
    size = ((p.sum(1) - hidden) ** 2).mean()
    return {"loss": bce + size_weight * size, "bce": bce, "size_penalty": size}


@torch.no_grad()
def metrics(p: torch.Tensor, obs: torch.Tensor | None, opp_hand: torch.Tensor, ply: torch.Tensor, bins: int = 10,
            unseen: torch.Tensor | None = None) -> dict[str, float]:
    """Held-out quality of probabilities `p` [B, 40] vs the uniform guess, overall and by
    phase: BCE per unseen card, ratio to uniform, expected calibration error, Σp error.
    `unseen` [B, 40] may be given instead of `obs`."""
    unseen = unseen_mask(obs) if unseen is None else unseen
    u = uniform_probs(unseen, opp_hand)
    y = opp_hand.float()

    def bce(q: torch.Tensor, m: torch.Tensor) -> float:
        q = q.clamp(1e-6, 1 - 1e-6)
        v = -(y * q.log() + (1 - y) * (1 - q).log())
        return float((v * m).sum() / m.sum().clamp_min(1))

    out: dict[str, float] = {}
    trick = ply // 2
    for name, (lo, hi) in {"all": (0, 99), **PHASES}.items():
        rows = (trick >= lo) & (trick < hi)
        m = unseen & rows[:, None]
        if m.sum() == 0:
            continue
        out[f"bce/{name}"] = bce(p, m)
        out[f"uniform_bce/{name}"] = bce(u, m)
        out[f"bce_ratio/{name}"] = out[f"bce/{name}"] / max(out[f"uniform_bce/{name}"], 1e-9)
    # calibration over unseen cards
    pv, yv = p[unseen], y[unseen]
    idx = (pv * bins).long().clamp(max=bins - 1)
    ece = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            ece += float(sel.float().mean() * (pv[sel].mean() - yv[sel].mean()).abs())
    out["ece"] = ece
    hidden = (opp_hand & unseen).sum(1).float()
    out["size_mae"] = float(((p * unseen).sum(1) - hidden).abs().mean())
    # probability mass on the true hidden cards (1 = certain, uniform = hidden / unseen)
    has = hidden > 0
    out["true_mass"] = float(((p * y * unseen).sum(1)[has] / hidden[has]).mean())
    out["uniform_true_mass"] = float(((u * y).sum(1)[has] / hidden[has]).mean())
    return out
