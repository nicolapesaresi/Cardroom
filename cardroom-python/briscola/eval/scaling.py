"""Search scaling test for AZ networks: how strength changes with simulations, c_puct
and prior_evals.

    uv run python -m briscola.eval.scaling --name scaling_gen1 runs/a/best.onnx runs/b/best.onnx

Per network:
  sims   — {200, 800, 3200, 12800} sims (c_puct 1.25, prior_evals 1) vs the same net at
           800 sims (self-reference) and vs a fixed agent (default ismcts:30000);
  params — at 800 sims, c_puct × prior_evals grid vs the 800-sim default.
Results: runs/<name>/metrics.jsonl (one record per match), results.md, scaling.png.
"""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import briscola  # noqa: F401,E402  (ORT_DYLIB_PATH)
from cardroom import briscola as br  # noqa: E402

from ..runs import Run, read_metrics  # noqa: E402
from ..train.az import match_score  # noqa: E402

SIMS = [200, 800, 3200, 12800]
C_PUCT = [0.75, 1.25, 2.0]
PRIOR_EVALS = [1, 4]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nets", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--rounds", type=int, default=400, help="paired deals per match")
    ap.add_argument("--agent", default="ismcts:30000")
    ap.add_argument("--margin-weight", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args(argv)
    run = Run(args.name, tensorboard=False)
    run.save_meta(vars(args), trainer="scaling")
    step = 0

    def match(net: Path, experiment: str, label: str, **kw) -> None:
        nonlocal step
        t = time.time()
        g = br.az_match(str(net), args.rounds, seed=args.seed, margin_weight=args.margin_weight, **kw)
        score, se, margin, rates = match_score(g)
        rec = {"net": net.parent.name, "experiment": experiment, "opponent": label,
               "sims": kw.get("sims", 800), "c_puct": kw.get("c_puct", 1.25), "prior_evals": kw.get("prior_evals", 1),
               "score": round(score, 4), "score_se": round(se, 4), "margin": round(margin, 2),
               "win_rate": round(rates["win_rate"], 4), "seconds": round(time.time() - t, 1)}
        run.log("scaling", step, rec, x="match")
        step += 1
        print(f"{rec['net']:16} {experiment:6} vs {label:14} sims {rec['sims']:5} c {rec['c_puct']:4} "
              f"pe {rec['prior_evals']}: {score:.3f} ± {se:.3f}  ({rec['seconds']:.0f}s)", flush=True)

    for net in map(Path, args.nets):
        for sims in SIMS:
            match(net, "sims", "self@800", sims=sims, opponent_model=str(net), opponent_sims=800,
                  opponent_c_puct=1.25, opponent_prior_evals=1)
            match(net, "sims", args.agent, sims=sims, opponent=args.agent)
        for c in C_PUCT:
            for pe in PRIOR_EVALS:
                if (c, pe) != (1.25, 1):
                    match(net, "params", "self@800", sims=800, c_puct=c, prior_evals=pe, opponent_model=str(net),
                          opponent_sims=800, opponent_c_puct=1.25, opponent_prior_evals=1)
    run.finish({"matches": step})
    run.close()
    report(run.dir)


def report(run_dir: Path) -> None:
    recs = [r for r in read_metrics(run_dir) if r["kind"] == "scaling"]
    nets = sorted({r["net"] for r in recs})
    lines = ["| net | experiment | opponent | sims | c_puct | prior_evals | score ± SE | margin |", "|" + "---|" * 8]
    lines += [f"| {r['net']} | {r['experiment']} | {r['opponent']} | {r['sims']} | {r['c_puct']} | {r['prior_evals']} | "
              f"{r['score']:.3f} ± {r['score_se']:.3f} | {r['margin']:+.1f} |" for r in recs]
    (run_dir / "results.md").write_text("\n".join(lines) + "\n")
    opponents = sorted({r["opponent"] for r in recs if r["experiment"] == "sims"})
    fig, axes = plt.subplots(1, len(opponents), figsize=(5 * len(opponents), 4), squeeze=False)
    for ax, opp in zip(axes[0], opponents):
        for net in nets:
            rs = sorted((r for r in recs if r["net"] == net and r["experiment"] == "sims" and r["opponent"] == opp),
                        key=lambda r: r["sims"])
            ax.errorbar([r["sims"] for r in rs], [r["score"] for r in rs], [2 * r["score_se"] for r in rs],
                        marker="o", capsize=3, label=net)
        ax.axhline(0.5, color="grey", lw=0.8, ls="--")
        ax.set(xscale="log", xlabel="simulations per move", ylabel="score (±2 SE)", title=f"vs {opp}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "scaling.png", dpi=120)
    print((run_dir / "results.md").read_text())


if __name__ == "__main__":
    main()
