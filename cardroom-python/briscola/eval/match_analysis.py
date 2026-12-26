"""Play-style analytics of a match from its recorded cards (`br.match_games` output).

The analysis notebook's metrics, computed from the ladder's own games (no replay):
where in the game points are won (by trick and phase), briscola / carico value, value
of leading vs following, mirror-pair concordance; plus style statistics that explain
*how* the points move: what each player leads with, how it answers a lead (take,
dodge, spend a briscola, give a carico), and how it spends its briscole over time.

Cards are canonical ids: suit * 10 + face, trump suit = 0; face ids 0..9 = A 2 3 4 5 6 7
8 9 10 (8 = fante, 9 = cavallo, 10 = re).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

POINTS = np.array([11, 0, 10, 0, 0, 0, 0, 2, 3, 4] * 4)
RANK = np.array([10, 1, 9, 2, 3, 4, 5, 6, 7, 8] * 4)
SUIT = np.arange(40) // 10
PHASES = [(1, 5), (6, 10), (11, 17), (18, 20)]  # 17 tricks with draws; the last 3 with the deck empty


def phase_name(lo: int, hi: int) -> str:
    return f"tricks {lo}-{hi}"


def beats(second: np.ndarray, first: np.ndarray) -> np.ndarray:
    """Does the second card of a trick beat the first?"""
    s2, s1 = SUIT[second], SUIT[first]
    return np.where(s2 == s1, RANK[second] > RANK[first], s2 == 0)


def tricks(g: dict) -> pd.DataFrame:
    """One row per trick, from player A's point of view (`a_seat`)."""
    plays, seats = np.asarray(g["plays"]), np.asarray(g["seats"])
    n = len(plays)
    first, second = plays[:, 0::2], plays[:, 1::2]  # [n, 20]
    leader_seat = seats[:, 0::2]
    a_seat = np.asarray(g["a_seat"])[:, None]
    a_leads = leader_seat == a_seat
    second_wins = beats(second, first)
    a_takes = np.where(a_leads, ~second_wins, second_wins)
    pts = POINTS[first] + POINTS[second]
    a_card = np.where(a_leads, first, second)
    b_card = np.where(a_leads, second, first)
    df = pd.DataFrame({
        "game": np.repeat(np.asarray(g["game"]), 20),
        "trick": np.tile(np.arange(1, 21), n),
        "a_leads": a_leads.ravel(),
        "a_card": a_card.ravel(),
        "b_card": b_card.ravel(),
        "points": pts.ravel(),
        "a_takes": a_takes.ravel(),
    })
    df["round"] = df["game"] // 2
    df["a_signed"] = np.where(df["a_takes"], df["points"], -df["points"])
    return df


def check(g: dict, df: pd.DataFrame) -> None:
    """The points recomputed from the cards must equal the engine's."""
    a = np.asarray(g["a_seat"])
    pa = np.where(a == 0, g["points0"], g["points1"])
    got = df.assign(p=np.where(df["a_takes"], df["points"], 0)).groupby("game")["p"].sum().to_numpy()
    assert (got == pa).all(), "trick reconstruction disagrees with the engine's points"


def kind(card: np.ndarray) -> np.ndarray:
    """briscola / carico (A or 3, not trump) / figure (8 9 10, not trump) / liscio (0 points)."""
    k = np.full(card.shape, "liscio", dtype=object)
    k[POINTS[card] >= 2] = "figure"
    k[POINTS[card] >= 10] = "carico"
    k[SUIT[card] == 0] = "briscola"
    return k


def side(df: pd.DataFrame, who: str) -> pd.DataFrame:
    """The tricks from one player's view: card, opp_card, leads, takes, signed."""
    a = who == "a"
    return pd.DataFrame({
        "game": df["game"], "round": df["round"], "trick": df["trick"], "points": df["points"],
        "card": df["a_card"] if a else df["b_card"],
        "opp": df["b_card"] if a else df["a_card"],
        "leads": df["a_leads"] if a else ~df["a_leads"],
        "takes": df["a_takes"] if a else ~df["a_takes"],
        "signed": df["a_signed"] if a else -df["a_signed"],
    })


def style(s: pd.DataFrame) -> dict:
    """Style statistics of one player (rows of `side`)."""
    out = {}
    k = kind(s["card"].to_numpy())
    ko = kind(s["opp"].to_numpy())
    lead, follow = s["leads"].to_numpy(), ~s["leads"].to_numpy()
    deck = (s["trick"] <= 17).to_numpy()
    # what it leads with (deck phase: the hand still refills)
    for kk in ("liscio", "figure", "carico", "briscola"):
        out[f"lead_{kk}"] = float((k[lead & deck] == kk).mean())
    # how it answers a lead, by what was led (deck phase)
    for led in ("liscio", "figure", "carico"):
        m = follow & deck & (ko == led)
        if m.any():
            out[f"vs_{led}_take"] = float(s["takes"].to_numpy()[m].mean())
            out[f"vs_{led}_trump"] = float((k[m] == "briscola").mean())
    m = follow & deck & (ko == "liscio")
    out["vs_liscio_give_carico"] = float(((k[m] == "carico") & ~s["takes"].to_numpy()[m]).mean()) if m.any() else np.nan
    # points handed over: cards of its own that the opponent took
    own_pts = POINTS[s["card"].to_numpy()]
    out["points_given_per_game"] = float(own_pts[~s["takes"].to_numpy()].sum() / s["game"].nunique())
    out["carichi_lost_per_game"] = float(((k == "carico") & ~s["takes"].to_numpy()).sum() / s["game"].nunique())
    out["carichi_won_per_game"] = float(((ko == "carico") & s["takes"].to_numpy()).sum() / s["game"].nunique())
    # briscole: how many it plays per phase, and what they win
    for lo, hi in PHASES:
        m = (s["trick"] >= lo).to_numpy() & (s["trick"] <= hi).to_numpy()
        out[f"briscole_{lo}_{hi}"] = float((k[m] == "briscola").sum() / s["game"].nunique())
    b = k == "briscola"
    out["briscola_ev"] = float(s["signed"].to_numpy()[b].mean())
    out["briscola_take_rate"] = float(s["takes"].to_numpy()[b].mean())
    out["carico_ev"] = float(s["signed"].to_numpy()[k == "carico"].mean())
    out["lead_ev"] = float(s["signed"].to_numpy()[lead].mean())
    out["follow_ev"] = float(s["signed"].to_numpy()[follow].mean())
    out["lead_share"] = float(lead.mean())
    return out


def concordance(g: dict) -> dict:
    """Mirror pairs: games 2k and 2k+1 share a deal with seats swapped."""
    a = np.asarray(g["a_seat"])
    margin = np.where(a == 0, g["points0"] - g["points1"], g["points1"] - g["points0"])
    res = np.sign(margin).reshape(-1, 2)
    flipped = (res[:, 0] * res[:, 1] == -1)
    both_a, both_b = (res == 1).all(1), (res == -1).all(1)
    soft_a = ((res == 1).any(1) & (res == 0).any(1))
    soft_b = ((res == -1).any(1) & (res == 0).any(1))
    n = len(res)
    return {"pairs": n, "concordant": flipped.mean(), "a_win_both": both_a.mean(), "b_win_both": both_b.mean(),
            "a_win_draw": soft_a.mean(), "b_win_draw": soft_b.mean(), "both_draw": (res == 0).all(1).mean()}


def analyse(g: dict) -> dict:
    """Everything for one match: `phase` (A's net points by phase), `by_trick`, styles, pairs."""
    df = tricks(g)
    check(g, df)
    n_games = df["game"].nunique()
    by_trick = df.groupby("trick")["a_signed"].mean()
    phase = {phase_name(lo, hi): float(df.loc[df["trick"].between(lo, hi), "a_signed"].sum() / n_games)
             for lo, hi in PHASES}
    return {"df": df, "by_trick": by_trick, "phase": phase, "a": style(side(df, "a")),
            "b": style(side(df, "b")), "pairs": concordance(g)}
