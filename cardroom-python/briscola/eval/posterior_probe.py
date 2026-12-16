"""Belief "C" probe: how much of the opponent's hand can be inferred at best?

The exact posterior over the opponent's hand under our own policy network (Rust
`agents::belief::posterior`) is compared with uniform and the learned belief net B on the same
positions: games of an AZ agent against itself, every decision while the deck is not
empty. C is evaluation only (thousands of network calls per opponent move).

    uv run python -m briscola.eval.posterior_probe --name post_mw05 \\
        --net models/briscola/az_mlp_s_mw05.onnx --belief models/briscola/belief_B_mw05_tf.onnx

Writes runs/<name>/metrics.json and results.md (BCE ratio to uniform by phase, ECE,
true-card mass).
"""
import argparse
import json
import time
from pathlib import Path

import torch

from cardroom import briscola as br

from ..belief import metrics

REPO = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--net", required=True, help="policy network: plays (AZ) and is C's opponent model")
    ap.add_argument("--belief", default=None, help="belief net B to compare (ONNX with a belief output)")
    ap.add_argument("--sims", type=int, default=800)
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", default="1:0,1:0.05,0.5:0.05,2:0.05,1:0.2",
                    help="C emission models, tau:eps comma-separated")
    args = ap.parse_args(argv)

    for k in ("net", "belief"):
        if getattr(args, k):
            setattr(args, k, str((REPO / getattr(args, k)).resolve()))
    models = [tuple(float(x) for x in m.split(":")) for m in args.models.split(",")]
    names = ["uniform"] + (["B"] if args.belief else []) + [f"C(τ{t:g},ε{e:g})" for t, e in models]
    t = time.time()
    r = br.posterior_probe(f"az:{args.net}:{args.sims}", args.net, models, args.games, seed=args.seed, belief=args.belief)
    secs = time.time() - t
    unseen, truth = torch.from_numpy(r["unseen"]), torch.from_numpy(r["truth"])
    ply = torch.from_numpy(r["ply"])
    out = {"args": vars(args), "positions": len(ply), "seconds": round(secs, 1), "methods": {}}
    for name, p in zip(names, r["probs"]):
        out["methods"][name] = metrics(torch.from_numpy(p), None, truth, ply, unseen=unseen)

    d = REPO / "runs" / args.name
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(out, indent=1))
    cols = ["bce_ratio/all", "bce_ratio/early", "bce_ratio/mid", "bce_ratio/late", "ece", "size_mae", "true_mass"]
    lines = [f"{args.games} games of az:{Path(args.net).parent.name}:{args.sims}, {len(ply):,} positions, {secs:.0f}s",
             "", "| method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, m in out["methods"].items():
        lines.append(f"| {name} | " + " | ".join(f"{m.get(c, float('nan')):.3f}" for c in cols) + " |")
    (d / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
