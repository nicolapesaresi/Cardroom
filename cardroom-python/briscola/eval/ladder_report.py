"""Analytics report of a ladder run: why the results are what they are.

    uv run python -m briscola.eval.ladder_report runs/<ladder> [--endgames 1000]

Reads the games each match saved (`games/<a>__<b>.npz`, see `ladder.py`) and writes
`analysis.md` + `figures/`: Elo and scores, margins, where in the game each matchup's
points are won, every player's style profile, mirror-pair concordance and (optionally)
endgame accuracy against exact minimax. Metrics: `match_analysis.py`.
"""
import argparse
import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ..runs import REPO_ROOT, read_metrics, read_meta
from .match_analysis import PHASES, analyse, phase_name

STYLE_ROWS = [
    ("lead_liscio", "leads a liscio (0-point card)", "%"),
    ("lead_figure", "leads a figure (8/9/10)", "%"),
    ("lead_carico", "leads a carico (A/3)", "%"),
    ("lead_briscola", "leads a briscola", "%"),
    ("vs_liscio_take", "takes an opponent's liscio", "%"),
    ("vs_liscio_trump", "… using a briscola", "%"),
    ("vs_liscio_give_carico", "throws a carico on a liscio and loses it", "%"),
    ("vs_figure_take", "takes an opponent's figure", "%"),
    ("vs_figure_trump", "… using a briscola", "%"),
    ("vs_carico_take", "takes an opponent's carico", "%"),
    ("vs_carico_trump", "… using a briscola", "%"),
    ("carichi_won_per_game", "opponent carichi captured / game", "n"),
    ("carichi_lost_per_game", "own carichi lost / game", "n"),
    ("points_given_per_game", "own card points the opponent takes / game", "n"),
    ("briscole_1_5", "briscole played, tricks 1-5 / game", "n"),
    ("briscole_6_10", "briscole played, tricks 6-10 / game", "n"),
    ("briscole_11_17", "briscole played, tricks 11-17 / game", "n"),
    ("briscole_18_20", "briscole played, tricks 18-20 / game", "n"),
    ("briscola_take_rate", "briscola wins its trick", "%"),
    ("briscola_ev", "net points per briscola played", "n"),
    ("carico_ev", "net points per carico played", "n"),
    ("lead_ev", "net points per trick when leading", "n"),
    ("follow_ev", "net points per trick when following", "n"),
    ("lead_share", "share of tricks it leads", "%"),
]


def load(run_dir: Path) -> tuple[list[dict], dict]:
    recs = [r for r in read_metrics(run_dir) if r["kind"] == "match"]
    out = {}
    for r in recs:
        path = run_dir / "games" / f"{r['a']}__{r['b']}.npz"
        if path.exists():
            out[r["a"], r["b"]] = analyse(dict(np.load(path)))
    return recs, out


def endgames(players: dict[str, str], n: int, seed: int = 7) -> pd.DataFrame:
    """Endgame accuracy vs minimax per player (`endgame_eval` example binary)."""
    from .ladder import resolve
    binary = REPO_ROOT / "cardroom" / "target" / "release" / "examples" / "endgame_eval"
    subprocess.run(["cargo", "build", "--release", "--example", "endgame_eval", "--features", "onnx"],
                   cwd=REPO_ROOT / "cardroom", check=True, capture_output=True)
    rows = []
    for name, spec in players.items():
        if spec.startswith(("cheat", "random")):
            continue
        res = subprocess.run([str(binary), resolve(spec), str(n), "--csv", "--seed", str(seed)],
                             capture_output=True, text=True, cwd=REPO_ROOT / "cardroom", check=True)
        eg = pd.read_csv(io.StringIO(res.stdout))
        rows.append({"player": name, "point_optimal": eg.point_optimal.sum() / eg.decisions.sum(),
                     "result_optimal": eg.result_optimal.sum() / eg.decisions.sum(),
                     "points_lost": eg.regret_points.mean(), "worse_result": eg.regret_result.mean()})
        print(f"endgames {name}: {rows[-1]}", flush=True)
    return pd.DataFrame(rows).set_index("player")


def fmt(v: float, unit: str) -> str:
    return "" if pd.isna(v) else (f"{100 * v:.0f}%" if unit == "%" else f"{v:+.2f}" if "ev" in unit else f"{v:.2f}")


def style_table(an: dict, order: list[str], exclude: tuple[str, ...] = ("random",)) -> pd.DataFrame:
    """Each player's style averaged over its matches against everyone but `exclude`
    (and weighted equally per opponent)."""
    per: dict[str, list[dict]] = {p: [] for p in order}
    for (a, b), r in an.items():
        if b not in exclude:
            per[a].append(r["a"])
        if a not in exclude:
            per[b].append(r["b"])
    return pd.DataFrame({p: pd.DataFrame(v).mean() for p, v in per.items() if v})


def report(run_dir: Path, n_endgames: int = 0) -> str:
    from .ladder import elo
    recs, an = load(run_dir)
    meta = read_meta(run_dir)
    players = meta.get("players", {})
    names = list(dict.fromkeys([r["a"] for r in recs] + [r["b"] for r in recs]))
    anchor = "bot" if "bot" in names else names[0]
    ratings = elo(recs, names, anchor)
    order = sorted(names, key=lambda n: -ratings[n])
    by = {(r["a"], r["b"]): r for r in recs}

    def get(a, b, key, flip):
        if (a, b) in by:
            return by[a, b][key]
        if (b, a) in by:
            return flip(by[b, a][key])
        return None

    L = [f"# Ladder analysis — {run_dir.name}", ""]
    L += [f"{len(recs)} matches; {recs[0]['games'] // 2 if recs else 0} paired deals each (same deal, seats swapped). "
          f"Elo: Bradley–Terry, {anchor} = 0. Scores: row player vs column player, draws count half.", ""]
    L += ["## Elo and scores", "", "| | Elo | " + " | ".join(order) + " |", "|---|---|" + "---|" * len(order)]
    for a in order:
        cells = []
        for b in order:
            s, se = get(a, b, "score", lambda x: 1 - x), get(a, b, "score_se", lambda x: x)
            cells.append("" if s is None else f"{s:.3f} ± {se:.3f}")
        L.append(f"| **{a}** | {ratings[a]:+.0f} | " + " | ".join(cells) + " |")
    L += ["", "## Point margin (row player's points minus column player's, per game)", "",
          "| | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    for a in order:
        cells = [("" if (m := get(a, b, "margin", lambda x: -x)) is None else f"{m:+.1f}") for b in order]
        L.append(f"| **{a}** | " + " | ".join(cells) + " |")

    # where the points are won
    L += ["", "## Where the margin is made", "",
          "Net points per game of the first-named player, by phase. Tricks 1–17 are played with the "
          "deck (hands refill); 18–20 are the endgame with everything known.", "",
          "| match | " + " | ".join(phase_name(lo, hi) for lo, hi in PHASES) + " | total | score |",
          "|---|" + "---|" * (len(PHASES) + 2)]
    rank = {n: i for i, n in enumerate(order)}
    rows = []
    for (a, b), r in an.items():
        if rank[a] > rank[b]:  # show the higher-rated player first
            a, b, ph, sc = b, a, {k: -v for k, v in r["phase"].items()}, 1 - by[a, b]["score"]
        else:
            ph, sc = r["phase"], by[a, b]["score"]
        rows.append((rank[a], rank[b], f"| {a} vs {b} | " + " | ".join(f"{v:+.1f}" for v in ph.values())
                     + f" | {sum(ph.values()):+.1f} | {sc:.3f} |"))
    L += [row for *_, row in sorted(rows)]

    # style
    st = style_table(an, order)
    cols = [p for p in order if p in st.columns]
    L += ["", "## Play style", "",
          "Each player's statistics averaged over its matches against everyone except random "
          "(one weight per opponent). Opponent-dependent: read across a row.", "",
          "| | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for key, label, unit in STYLE_ROWS:
        if key in st.index:
            u = "ev" if key.endswith("_ev") else unit
            L.append(f"| {label} | " + " | ".join(fmt(st.loc[key, p], u) for p in cols) + " |")

    # concordance
    L += ["", "## Mirror pairs", "",
          "Each deal is played twice with seats swapped. *Flipped*: each player won once (the cards "
          "decided). *Won both*: the same player won from both sides (skill beat the cards).", "",
          "| match | flipped | first won both | second won both | win + draw (first / second) | both drawn |",
          "|---|---|---|---|---|---|"]
    for a, b in sorted(an, key=lambda k: (rank[k[0]], rank[k[1]])):
        p = an[a, b]["pairs"]
        L.append(f"| {a} vs {b} | {p['concordant']:.0%} | {p['a_win_both']:.0%} | {p['b_win_both']:.0%} | "
                 f"{p['a_win_draw']:.0%} / {p['b_win_draw']:.0%} | {p['both_draw']:.0%} |")

    if n_endgames:
        eg = endgames({n: players[n] for n in order if n in players}, n_endgames)
        L += ["", f"## Endgame vs exact minimax ({n_endgames} endgames × 2 seats)", "",
              "| player | point-optimal moves | result-optimal moves | points lost / endgame | worse result |",
              "|---|---|---|---|---|"]
        for p, r in eg.iterrows():
            L.append(f"| {p} | {r.point_optimal:.1%} | {r.result_optimal:.1%} | {r.points_lost:.2f} | {r.worse_result:.1%} |")

    figures(run_dir, an, order)
    L += ["", "Figures: `figures/margin_by_trick.png` (net points per trick, every match)."]
    text = "\n".join(L) + "\n"
    (run_dir / "analysis.md").write_text(text)
    return text


def figures(run_dir: Path, an: dict, order: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = run_dir / "figures"
    out.mkdir(exist_ok=True)
    rank = {n: i for i, n in enumerate(order)}
    keys = sorted(an, key=lambda k: (min(rank[k[0]], rank[k[1]]), max(rank[k[0]], rank[k[1]])))
    cols = 3
    rows = -(-len(keys) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.2 * rows), squeeze=False, sharey=True)
    for ax, (a, b) in zip(axes.flat, keys):
        bt = an[a, b]["by_trick"]
        if rank[a] > rank[b]:
            a, b, bt = b, a, -bt
        ax.bar(bt.index, bt.values, color=np.where(bt.values >= 0, "C0", "C3"))
        ax.axvline(17.5, color="gray", lw=0.8, ls="--")
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(f"{a} vs {b}  (total {bt.sum():+.1f})", fontsize=10)
        ax.set_xticks([1, 5, 10, 15, 17, 20])
    for ax in axes.flat[len(keys):]:
        ax.axis("off")
    fig.supxlabel("trick (dashed: deck runs out)")
    fig.supylabel("net points per game, first-named player")
    fig.tight_layout()
    fig.savefig(out / "margin_by_trick.png", dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--endgames", type=int, default=0, help="endgames per player vs minimax (0 = skip)")
    args = ap.parse_args(argv)
    path = Path(args.run_dir)
    print(report(path if path.is_absolute() else REPO_ROOT / path, args.endgames))


if __name__ == "__main__":
    main()
