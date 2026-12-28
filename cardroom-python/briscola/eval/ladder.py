"""Paired round robin between any players, with a score matrix and Elo ratings.

    uv run python -m briscola.eval.ladder --name ladder1 \\
        --player az=az:runs/x/best.onnx:800 --player bot=bot --player i30k=ismcts:30000 \\
        --player cheat_hand=cheat-hand:30000 --extra i100k=ismcts:100000:i30k

Specs: az:<onnx>[:sims][:c=][:mw=][:pe=][:belief=<onnx>][:be=], net:<onnx>, rebel:<onnx>[:iters][:mw=],
ismcts:N[:belief=<onnx>][:be=], cheat-hand:N / cheat-all:N
(see the opponent's hand / the whole deal: references only), any agent spec.
Paths are repo-relative. Results: runs/<name>/metrics.jsonl, results.md; every match's games
(deck and cards played; the Godot lab opens them) in games/, and the play analysis in
analysis.md + figures/ (ladder_report.py).
"""
import argparse
import math
import time

import numpy as np

import briscola  # noqa: F401  (ORT_DYLIB_PATH)
from cardroom import briscola as br

from ..runs import REPO_ROOT, Run, read_metrics
from ..train.az import match_score


def resolve(spec: str) -> str:
    """Make model paths in az:/net: specs and belief=<path> options absolute (repo-relative input)."""
    def absolute(path: str) -> str:
        return path if path.startswith("/") else str(REPO_ROOT / path)

    kind, _, rest = spec.partition(":")
    parts = rest.split(":") if rest else []
    if kind in ("az", "net", "rebel") and parts:
        parts[0] = absolute(parts[0])
    parts = [f"belief={absolute(p[7:])}" if p.startswith("belief=") else p for p in parts]
    return ":".join([kind, *parts]) if parts else spec


def elo(recs: list[dict], names: list[str], anchor: str) -> dict[str, float]:
    """Bradley–Terry ratings (draws count half) from the matches, `anchor` at 0."""
    idx = {n: i for i, n in enumerate(names)}
    r = np.zeros(len(names))
    for _ in range(2000):  # gradient ascent on the log-likelihood
        g = np.zeros(len(names))
        for m in recs:
            i, j, n = idx[m["a"]], idx[m["b"]], m["games"]
            p = 1 / (1 + 10 ** ((r[j] - r[i]) / 400))
            g[i] += n * (m["score"] - p)
            g[j] -= n * (m["score"] - p)
        r += 400 * g / max(1, sum(m["games"] for m in recs)) * 2
    r -= r[idx[anchor]]
    return {n: float(r[idx[n]]) for n in names}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--player", action="append", default=[], metavar="NAME=SPEC", help="round-robin player")
    ap.add_argument("--extra", action="append", default=[], metavar="NAME=SPEC:OPPONENT",
                    help="extra player that only plays OPPONENT (a round-robin name)")
    ap.add_argument("--rounds", type=int, default=500, help="paired deals per match")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--anchor", default="bot")
    ap.add_argument("--no-round-robin", action="store_true", help="play only the --extra matches")
    ap.add_argument("--endgames", type=int, default=1000, help="endgames per player vs minimax in the analysis (0 = skip)")
    args = ap.parse_args(argv)
    players = dict(p.split("=", 1) for p in args.player)
    pairs = [] if args.no_round_robin else [(a, b) for i, a in enumerate(players) for b in list(players)[i + 1:]]
    for e in args.extra:
        name, spec = e.split("=", 1)
        spec, _, opp = spec.rpartition(":")
        players[name] = spec
        pairs.append((name, opp))
    run = Run(args.name, tensorboard=False)
    run.save_meta(vars(args), trainer="ladder", players=players)
    print(f"{len(pairs)} matches × {args.rounds} deals", flush=True)
    for k, (a, b) in enumerate(pairs):
        t = time.time()
        g = br.match_games(resolve(players[a]), resolve(players[b]), args.rounds, seed=args.seed + k)
        score, se, margin, rates = match_score(g)
        (run.dir / "games").mkdir(exist_ok=True)
        np.savez_compressed(run.dir / "games" / f"{a}__{b}.npz", **g)
        rec = {"a": a, "b": b, "score": round(score, 4), "score_se": round(se, 4), "margin": round(margin, 2),
               "win_rate": round(rates["win_rate"], 4), "draw_rate": round(rates["draw_rate"], 4),
               "games": len(g["game"]), "seconds": round(time.time() - t, 1)}
        run.log("match", k, rec, x="match")
        print(f"[{k + 1}/{len(pairs)}] {a} vs {b}: {score:.3f} ± {se:.3f}, margin {margin:+.1f} ({rec['seconds']:.0f}s)",
              flush=True)
    run.finish({"matches": len(pairs)})
    run.close()
    print(report(run.dir, args.anchor))
    from .ladder_report import report as analysis
    print(analysis(run.dir, args.endgames))


def report(run_dir, anchor: str = "bot") -> str:
    recs = [r for r in read_metrics(run_dir) if r["kind"] == "match"]
    names = list(dict.fromkeys([r["a"] for r in recs] + [r["b"] for r in recs]))
    ratings = elo(recs, names, anchor if anchor in names else names[0])
    order = sorted(names, key=lambda n: -ratings[n])
    cell = {}
    for r in recs:
        cell[r["a"], r["b"]] = (r["score"], r["score_se"])
        cell[r["b"], r["a"]] = (1 - r["score"], r["score_se"])
    lines = ["Row player's score vs column player (± SE over paired deals); Elo: Bradley–Terry, "
             f"{anchor} = 0.", "", "| | Elo | " + " | ".join(order) + " |", "|---|---|" + "---|" * len(order)]
    for a in order:
        row = [f"{cell[a, b][0]:.3f} ± {cell[a, b][1]:.3f}" if (a, b) in cell else "" for b in order]
        lines.append(f"| **{a}** | {ratings[a]:+.0f} | " + " | ".join(row) + " |")
    text = "\n".join(lines) + "\n"
    (run_dir / "results.md").write_text(text)
    return text


if __name__ == "__main__":
    main()
