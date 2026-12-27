"""Self-play data for belief models: AZ self-play with a fixed network, saved with the
opponent's true hand (`opp_hand`) as labels.

    python -m briscola.train.belief_data --name mw005 --net models/briscola/az_mlp_s_mw005.onnx \
        [--games 100000] [--chunk 5000] [--set margin_weight=0.05]

Self-play parameters default to the network's run config (`config.toml` [selfplay] next to
the .onnx), so the data matches the policy the network was trained with. Output in
`runs/belief_data/<name>/`: `chunk_XXXX.npz` (obs as float16, legal, policy, opp_hand,
outcome, margin, game, ply), metrics.jsonl / TensorBoard per chunk, run.json. Resumable:
existing chunks are skipped; chunk k uses seed `seed + k` (games numbered globally).
"""
import argparse
import time
import tomllib
from pathlib import Path

import numpy as np

import briscola  # noqa: F401  (sets ORT_DYLIB_PATH before the Rust side loads a model)
from cardroom import briscola as br

from ..runs import DEFAULT_RUNS, Run

KEYS = ("obs", "legal", "policy", "opp_hand", "outcome", "margin", "game", "ply")
SP_KEYS = ("full_sims", "fast_sims", "p_full", "temp_plies", "temperature", "c_puct", "margin_weight",
           "prior_evals", "dirichlet_alpha", "dirichlet_eps", "batch")


def selfplay_config(net: Path, overrides: list[str]) -> dict:
    cfg_path = net.parent / "config.toml"
    sp = tomllib.loads(cfg_path.read_text())["selfplay"] if cfg_path.exists() else {}
    sp = {k: sp[k] for k in SP_KEYS if k in sp}
    for o in overrides:
        k, v = o.split("=", 1)
        if k not in SP_KEYS:
            raise SystemExit(f"unknown self-play key {k!r}; one of {SP_KEYS}")
        sp[k] = tomllib.loads(f"v = {v}")["v"]
    return sp


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--net", required=True, type=Path)
    p.add_argument("--games", type=int, default=100_000)
    p.add_argument("--chunk", type=int, default=5_000)
    p.add_argument("--seed", type=int, default=10_000_000)  # away from the training seeds
    p.add_argument("--set", action="append", default=[], help="self-play override, e.g. margin_weight=0.5")
    p.add_argument("--belief", type=Path, default=None, help="belief model (ONNX) for belief-weighted determinization")
    p.add_argument("--belief-eps", type=float, default=0.1)
    a = p.parse_args()

    sp = selfplay_config(a.net, a.set)
    run = Run(a.name, root=DEFAULT_RUNS / "belief_data", resume=True)
    cfg = {"net": str(a.net.resolve()), "games": a.games, "chunk": a.chunk, "seed": a.seed, "selfplay": sp,
           "belief": str(a.belief.resolve()) if a.belief else "", "belief_eps": a.belief_eps}
    run.save_config(cfg)
    run.save_meta(cfg)
    n_chunks = -(-a.games // a.chunk)
    print(f"{a.name}: {a.games} games from {a.net} in {n_chunks} chunks; self-play {sp}")
    for k in range(n_chunks):
        path = run.dir / f"chunk_{k:04d}.npz"
        if path.exists():
            continue
        n = min(a.chunk, a.games - k * a.chunk)
        t = time.time()
        s, g = br.self_play(str(a.net), n, seed=a.seed + k, **sp,
                            belief_model=str(a.belief) if a.belief else None, belief_eps=a.belief_eps)
        dt = time.time() - t
        s["game"] = s["game"] + k * a.chunk
        s["obs"] = s["obs"].astype(np.float16)  # one-hot / scaled features: exact enough
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **{key: s[key] for key in KEYS})
        tmp.rename(path)
        opp = s["opp_hand"]
        unseen = s["obs"][:, : br.N_CARDS * 50].reshape(-1, br.N_CARDS, 50)[:, :, 3] == 1
        hidden = (opp & unseen).sum(1)  # opponent cards the decider can't see
        stats = {
            "games": n, "samples": len(s["outcome"]), "seconds": dt, "games_per_s": n / dt,
            "sims_per_s": float(g["simulations"].sum() / dt),
            "seat0_score": float((np.sign(g["points0"] - g["points1"]) * 0.5 + 0.5).mean()),
            "hidden_cards_mean": float(hidden.mean()),
            "unseen_cards_mean": float(unseen.sum(1).mean()),
            # uniform-guess log-loss per unseen card (the baseline the belief models must beat)
            "uniform_bce": float(_uniform_bce(hidden, unseen.sum(1))),
            "mb": path.stat().st_size / 2**20,
        }
        run.log("data", (k + 1) * a.chunk, {key: round(v, 5) for key, v in stats.items()})
        print(f"[{a.name}] chunk {k + 1}/{n_chunks}: {n} games, {stats['samples']} samples in {dt:.0f}s "
              f"({stats['games_per_s']:.0f} games/s), {stats['mb']:.0f} MB")
    run.finish({"chunks": n_chunks, "games": a.games})
    run.close()


def _uniform_bce(hidden: np.ndarray, unseen: np.ndarray) -> float:
    """Mean BCE per unseen card when every unseen card gets p = hidden / unseen."""
    m = unseen > 0
    h, u = hidden[m].astype(float), unseen[m].astype(float)
    p = np.clip(h / u, 1e-6, 1 - 1e-6)
    return float(((-h * np.log(p) - (u - h) * np.log(1 - p)) / u).mean())


if __name__ == "__main__":
    main()
