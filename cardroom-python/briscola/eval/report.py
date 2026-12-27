"""Compare training runs, during or after training.

    uv run python -m briscola.eval.report runs/dmc_*                      # table
    uv run python -m briscola.eval.report runs/dmc_* --plot cmp.png       # dashboard
    uv run python -m briscola.eval.report runs/dmc_* --plot cmp.png --metrics eval:score/bot train:q_loss

Table: per run, model size, decisions, hours, last and best score per opponent
(± SE), and how it stopped. Dashboard: one panel per metric (`kind:metric` from
metrics.jsonl), every run overlaid, x = decisions (or --x elapsed for hours);
eval scores get ±1 SE bands. Live dashboards: `make tensorboard`.
"""
import argparse
from pathlib import Path

from ..runs import read_meta, read_metrics

DEFAULT_PANELS = [
    "eval:score/random", "eval:score/bot", "eval:score/ismcts:1000",
    "eval:margin/bot", "eval:value_brier/bot", "eval:win_ece/bot",
    "train:q_loss", "train:grad_norm", "train:q_gap_top2",
    "selfplay:draw_rate", "selfplay:abs_margin", "train:decisions_per_s",
]


def records(run_dir: Path, kind: str) -> list[dict]:
    return [m for m in read_metrics(run_dir) if m.get("kind") == kind]


def opponents(evals: list[dict]) -> list[str]:
    seen: list[str] = []
    for r in evals:
        for k in r:
            if k.startswith("score/") and k[6:] not in seen:
                seen.append(k[6:])
    return seen


def table(run_dirs: list[Path]) -> str:
    rows, opps = [], []
    for d in run_dirs:
        ev = records(d, "eval")
        if not ev:
            continue
        opps += [o for o in opponents(ev) if o not in opps]
        rows.append((d, ev))
    head = f"{'run':24} {'params':>9} {'decisions':>12} {'hours':>6} " + " ".join(f"{o + ' last / best':>26}" for o in opps) + "  status"
    lines = [head, "-" * len(head)]
    for d, ev in rows:
        meta = read_meta(d)
        last = ev[-1]
        cells = []
        for o in opps:
            pts = [(r[f"score/{o}"], r.get(f"score_se/{o}", r.get(f"se/{o}", 0.0))) for r in ev if f"score/{o}" in r]
            if not pts:
                cells.append(" " * 26)
                continue
            best = max(pts)
            cells.append(f"{pts[-1][0]:.3f}±{pts[-1][1]:.3f} / {best[0]:.3f}".rjust(26))
        status = meta.get("summary", {}).get("stopped", "running?")
        params = f"{meta['params']:,}" if meta.get("params") else ""
        progress = f"{last['decisions']:,}" if "decisions" in last else f"gen {last.get('generation', '?')}"
        lines.append(f"{d.name:24} {params:>9} {progress:>12} {last.get('elapsed', last.get('time', 0)) / 3600:>6.2f} "
                     + " ".join(cells) + f"  {status}")
    return "\n".join(lines)


def plot(run_dirs: list[Path], out: Path, panels: list[str], x_key: str = "decisions") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {d.name: read_metrics(d) for d in run_dirs}
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color = {name: palette[i % len(palette)] for i, name in enumerate(data)}  # one colour per run everywhere
    present = [p for p in panels if any(_series(m, p, x_key)[0] for m in data.values())]
    if not present:
        raise SystemExit("none of the requested metrics are logged in these runs")
    cols = min(3, len(present))
    rows = (len(present) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.4 * rows), squeeze=False)
    for ax, panel in zip(axes.flat, present):
        for name, metrics in data.items():
            x, y, se = _series(metrics, panel, x_key)
            if not x:
                continue
            ax.plot(x, y, label=name, lw=1.2, color=color[name])
            if se:
                ax.fill_between(x, [a - b for a, b in zip(y, se)], [a + b for a, b in zip(y, se)], color=color[name], alpha=0.15)
        if ":score/" in panel:
            ax.axhline(0.5, color="grey", lw=0.8, ls="--")
        ax.set_title(panel, fontsize=10)
        ax.set_xlabel("hours" if x_key == "elapsed" else x_key)
        if ax.get_xlim()[1] > 1e6:
            ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(present):]:
        ax.axis("off")
    handles = [plt.Line2D([], [], color=color[n], label=n) for n in data]
    fig.legend(handles=handles, loc="upper center", ncol=min(4, len(handles)), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.25 / rows))
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


def _series(metrics: list[dict], panel: str, x_key: str) -> tuple[list, list, list]:
    kind, _, key = panel.partition(":")
    se_key = key.replace("score/", "score_se/", 1) if key.startswith("score/") else None
    x, y, se = [], [], []
    for m in metrics:
        if m.get("kind") != kind or key not in m:
            continue
        xv = m.get(x_key, m.get("generation", m.get("time", 0)))
        x.append(xv / 3600 if x_key == "elapsed" else xv)
        y.append(m[key])
        if se_key:
            se.append(m.get(se_key, m.get(key.replace("score/", "se/", 1), 0.0)))
    return x, y, se


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--plot", type=Path, default=None, help="write a dashboard PNG")
    ap.add_argument("--metrics", nargs="+", default=DEFAULT_PANELS, help="panels as kind:metric")
    ap.add_argument("--x", default="decisions", choices=["decisions", "generation", "elapsed"],
                    help="x axis (runs without it fall back to generation)")
    args = ap.parse_args(argv)
    runs = [r for r in args.runs if r.is_dir()]
    print(table(runs))
    if args.plot:
        plot(runs, args.plot, args.metrics, args.x)


if __name__ == "__main__":
    main()
