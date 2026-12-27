"""Does a belief model read the opponent's play? Checks on held-out self-play positions.

    uv run python -m briscola.eval.belief_probe runs/belief_B_mw05 [runs/belief_A_mw05 ...] \
        [--data runs/belief_data/mw05] [--chunks 2]

A model is a belief run dir (checkpoints/best.pt) or an AZ run's last checkpoint:
`runs/az_x:B` (its belief net) or `runs/az_x:A` (the belief head on its trunk).

Per model, mean P(card in opponent's hand) on unseen cards, compared with the uniform
guess (hidden / unseen) and with how often the card really was there (the label):

- **start**: the leader's first decision (nothing played): must equal uniform.
- **refused trump**: last trick I led a non-trump carico (A or 3) and the opponent let me
  take it without trumping. Unseen trumps should be *less* likely (it had none then, or
  kept them; it may have drawn one since).
- **no strozzo**: last trick I led a non-trump card below the 3 and the opponent did not
  win it. The unseen A / 3 of that suit should be *less* likely (it could have taken it).
  Control: the unseen A / 3 of the other non-trump suits in the same positions.
- **trumped**: last trick the opponent trumped my non-trump lead: trumps are neither
  excluded nor implied (control).

Data: the last `--chunks` chunks of the data dir (the trainer's held-out games).
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from cardroom import briscola as br

from .. import belief, models
from ..runs import REPO_ROOT

N, F = br.N_CARDS, br.CARD_FEATURES
LOC_UNSEEN, BY_ME, BY_OPP, LED, FOLLOWED, WON_BY_ME, WON_BY_OPP = 3, 6, 7, 8, 9, 10, 11
TRICK, POINTS, RANK = 14, 48, 49


def _path(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else REPO_ROOT / q


def load(data: Path, chunks: int) -> dict:
    files = sorted(data.glob("chunk_*.npz"))[-chunks:]
    out = {k: [] for k in ("obs", "opp_hand", "ply")}
    for f in files:
        z = np.load(f)
        for k in out:
            out[k].append(z[k])
    return {k: np.concatenate(v) for k, v in out.items()}


def load_model(spec: str) -> torch.nn.Module:
    path, _, which = spec.partition(":")
    if which:
        ck = torch.load(_path(path) / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
        ck = ck["belief_net"] if which == "B" else ck
    else:
        ck = torch.load(_path(path) / "checkpoints" / "best.pt", map_location="cpu")
    m = models.build(ck["model_cfg"]).eval()
    m.load_state_dict(ck["model"])
    return m


@torch.no_grad()
def predict(spec: str, obs: np.ndarray) -> np.ndarray:
    m = load_model(spec)
    out = [torch.sigmoid(m(torch.from_numpy(obs[i : i + 8192].astype(np.float32))).belief).numpy()
           for i in range(0, len(obs), 8192)]
    return np.concatenate(out)


def last_trick(cards: np.ndarray, ply: np.ndarray):
    """Per row: (my lead card, opponent's reply, I won) of the previous trick, or -1."""
    t = ply // 2 - 1
    rows = np.arange(len(ply))
    lead, reply = np.full(len(ply), -1), np.full(len(ply), -1)
    won = np.zeros(len(ply), bool)
    ok = t >= 0
    in_t = np.zeros(cards.shape[:2], bool)
    in_t[ok] = cards[ok][:, :, TRICK:TRICK + 20][np.arange(ok.sum()), :, t[ok]] > 0.5
    led_by_me = in_t & (cards[:, :, LED] > 0.5) & (cards[:, :, BY_ME] > 0.5)
    reply_by_opp = in_t & (cards[:, :, FOLLOWED] > 0.5) & (cards[:, :, BY_OPP] > 0.5)
    has = led_by_me.any(1) & reply_by_opp.any(1)
    lead[has] = led_by_me[has].argmax(1)
    reply[has] = reply_by_opp[has].argmax(1)
    won[has] = cards[rows[has], lead[has], WON_BY_ME] > 0.5
    return lead, reply, won


def stats(p: np.ndarray, u: np.ndarray, y: np.ndarray, mask: np.ndarray) -> tuple[int, float, float, float]:
    """(cards, mean model p, mean uniform p, empirical frequency) over the masked cells."""
    n = int(mask.sum())
    if n == 0:
        return 0, float("nan"), float("nan"), float("nan")
    return n, float(p[mask].mean()), float(u[mask].mean()), float(y[mask].mean())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="belief run dirs (checkpoints/best.pt)")
    ap.add_argument("--data", default="runs/belief_data/mw05")
    ap.add_argument("--chunks", type=int, default=2)
    a = ap.parse_args(argv)

    d = load(_path(a.data), a.chunks)
    obs, y, ply = d["obs"], d["opp_hand"], d["ply"]
    cards = obs[:, : N * F].reshape(-1, N, F).astype(np.float32)
    unseen = cards[:, :, LOC_UNSEEN] > 0.5
    u = belief.uniform_probs(torch.from_numpy(unseen), torch.from_numpy(y)).numpy()
    lead, reply, won = last_trick(cards, ply)
    suit = np.arange(N) // 10
    points = cards[0, :, POINTS] * 11  # static per card
    rank = cards[0, :, RANK]
    carico = points >= 10  # A (11) and 3 (10)

    lead_suit = np.where(lead >= 0, lead // 10, -1)
    lead_carico = (lead >= 0) & carico[np.maximum(lead, 0)]
    reply_trump = (reply >= 0) & (reply // 10 == 0)

    rows = {}
    rows["start (ply 0), all unseen"] = (ply == 0)[:, None] & unseen
    refused = (lead >= 0) & (lead_suit > 0) & lead_carico & ~reply_trump & won
    rows["refused trump: unseen trumps"] = refused[:, None] & unseen & (suit == 0)[None]
    trumped = (lead >= 0) & (lead_suit > 0) & reply_trump & ~won
    rows["trumped my lead: unseen trumps (control)"] = trumped[:, None] & unseen & (suit == 0)[None]
    low_lead = (lead >= 0) & (lead_suit > 0) & ~lead_carico & won
    # carichi of the led suit that would have beaten my card
    beats = carico[None] & (suit[None] == lead_suit[:, None]) & (rank[None] > rank[np.maximum(lead, 0)][:, None])
    rows["no strozzo: unseen A/3 of the led suit"] = low_lead[:, None] & unseen & beats
    rows["no strozzo: unseen A/3 of other suits (control)"] = (
        low_lead[:, None] & unseen & carico[None] & (suit[None] > 0) & (suit[None] != lead_suit[:, None]))
    rows["all positions, unseen trumps"] = unseen & (suit == 0)[None] & (ply >= 2)[:, None]

    print(f"{len(ply)} held-out positions from {a.data} (last {a.chunks} chunks)\n")
    preds = {Path(r).name: predict(r, obs) for r in a.runs}
    head = "| situation | cards | uniform | true freq | " + " | ".join(preds) + " |"
    print(head)
    print("|---|---|---|---|" + "---|" * len(preds))
    for name, mask in rows.items():
        n, _, mu, fy = stats(u, u, y, mask)
        cells = [f"{stats(p, u, y, mask)[1]:.3f}" for p in preds.values()]
        print(f"| {name} | {n} | {mu:.3f} | {fy:.3f} | " + " | ".join(cells) + " |")
    start = (ply == 0)[:, None] & unseen
    for name, p in preds.items():
        dev = np.abs(p - u)[start]
        print(f"\n{name} at ply 0: |p − uniform| mean {dev.mean():.4f}, max {dev.max():.4f}")


if __name__ == "__main__":
    main()
