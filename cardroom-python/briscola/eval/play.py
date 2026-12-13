"""Matches between a network policy and the Rust reference agents, over paired
deals (each deal played twice with seats swapped)."""
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import torch

from cardroom import briscola as br

from ..models import masked

# (obs [m, OBS_SIZE] f32, legal [m, 40] bool) → card ids [m]
Policy = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass
class MatchResult:
    opponent: str
    rounds: int
    wins: int
    losses: int
    draws: int
    score: float  # (wins + draws/2) / games
    score_se: float  # standard error over rounds (paired deals)
    avg_margin: float
    samples: dict | None = None  # the caller's decisions, when played with record=True

    def as_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k != "samples"}


def greedy_policy(model: torch.nn.Module, device: torch.device) -> Policy:
    """Highest-scoring legal card."""

    @torch.no_grad()
    def act(obs: np.ndarray, legal: np.ndarray) -> np.ndarray:
        o = torch.from_numpy(obs).to(device)
        l = torch.from_numpy(legal).to(device)
        return masked(model(o).action, l).argmax(dim=1).cpu().numpy()

    return act


def random_policy(seed: int | None = None) -> Policy:
    rng = np.random.default_rng(seed)
    return lambda obs, legal: (rng.random(legal.shape) * legal).argmax(axis=1)


def play_match(
    policy: Policy, opponent: str, rounds: int, n_envs: int = 256, seed: int | None = 0, record: bool = False
) -> MatchResult:
    games = 2 * rounds
    env = br.VecEnv(min(n_envs, games), opponent=opponent, paired=True, max_games=games, record=record, seed=seed)
    while not env.done:
        _, obs, legal, _ = env.observe()
        if len(obs):
            env.step(policy(obs, legal).astype(np.int64))
    r = env.drain_results()
    seat = r["caller_seat"]
    mine = np.where(seat == 0, r["points0"], r["points1"])
    margin = 2 * mine - 120
    per_game = np.sign(margin) * 0.5 + 0.5  # 1 win, 0.5 draw, 0 loss
    per_round = np.bincount(r["game"] // 2, weights=per_game, minlength=rounds) / 2
    se = per_round.std(ddof=1) / math.sqrt(rounds) if rounds > 1 else float("nan")
    return MatchResult(
        opponent=opponent,
        rounds=rounds,
        wins=int((margin > 0).sum()),
        losses=int((margin < 0).sum()),
        draws=int((margin == 0).sum()),
        score=float(per_game.mean()),
        score_se=float(se),
        avg_margin=float(margin.mean()),
        samples=env.drain_samples() if record else None,
    )
