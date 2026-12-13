"""Run directories and logging, shared by every trainer.

    runs/<name>/
      run.json        metadata: config, git commit (+ dirty flag), versions, device, model size
      config.toml     the resolved config (re-runnable with --config)
      metrics.jsonl   every logged record (source of truth for `briscola.eval.report`)
      tb/             TensorBoard events (live: `make tensorboard`, overlays every run)
      checkpoints/    last.pt, best.pt, one per evaluation

`Run.log(kind, step, metrics)` writes a JSONL record and the TensorBoard scalars
`<kind>/<metric>` at x = step (decisions collected), so every run shares one x axis
and can be compared directly.
"""
import json
import math
import platform
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config as config_mod

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = REPO_ROOT / "runs"


def git_state() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except OSError:
        return {}


class Run:
    def __init__(self, name: str, root: str | Path | None = None, resume: bool = False, tensorboard: bool = True):
        self.dir = Path(root or DEFAULT_RUNS) / name
        if self.dir.exists() and not resume and any(self.dir.iterdir()):
            raise FileExistsError(f"{self.dir} exists: pick another name or pass --resume")
        (self.dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        self.name = name
        self._start = time.time()
        self._elapsed0 = self._previous_elapsed() if resume else 0.0
        self._tb = None
        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self._tb = SummaryWriter(str(self.dir / "tb"))

    def _previous_elapsed(self) -> float:
        prev = read_metrics(self.dir)
        return max((m.get("elapsed", 0.0) for m in prev), default=0.0)

    @property
    def elapsed(self) -> float:
        """Wall-clock seconds of training, continued across --resume."""
        return self._elapsed0 + time.time() - self._start

    # ---- metadata ----------------------------------------------------------------
    def save_config(self, cfg: dict) -> None:
        (self.dir / "config.toml").write_text(config_mod.dumps(cfg) + "\n")

    def save_meta(self, cfg: dict, **extra: Any) -> None:
        import torch

        meta = {
            "name": self.name,
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "host": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "git": git_state(),
            "config": cfg,
            **extra,
        }
        path = self.dir / "run.json"
        if path.exists():  # resumed: keep the history of starts
            old = json.loads(path.read_text())
            meta["previous_starts"] = old.get("previous_starts", []) + [old.get("started")]
        path.write_text(json.dumps(meta, indent=2, default=str) + "\n")
        if self._tb is not None:
            self._tb.add_text("config", "```toml\n" + config_mod.dumps(cfg) + "\n```", 0)
            self._tb.add_text("meta", "```json\n" + json.dumps({k: v for k, v in meta.items() if k != "config"}, indent=2, default=str) + "\n```", 0)

    # ---- metrics -----------------------------------------------------------------
    def log(self, kind: str, step: int, metrics: dict[str, Any], x: str = "decisions") -> dict[str, Any]:
        """`x` names the step axis: "decisions" (DMC) or "generation" (AZ)."""
        record = {"kind": kind, x: step, "elapsed": round(self.elapsed, 1), **metrics}
        with open(self.dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        if self._tb is not None:
            for key, value in metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                    self._tb.add_scalar(f"{kind}/{key}", value, step, walltime=time.time())
            self._tb.add_scalar(f"{kind}/elapsed_hours", record["elapsed"] / 3600, step)
            self._tb.flush()
        return record

    def histogram(self, tag: str, step: int, values) -> None:
        if self._tb is not None:
            self._tb.add_histogram(tag, values, step)

    def figure(self, tag: str, step: int, fig) -> None:
        if self._tb is not None:
            self._tb.add_figure(tag, fig, step)

    def finish(self, summary: dict[str, Any]) -> None:
        """Final summary: run.json, a JSONL record, and the TensorBoard HParams table
        (one row per run, for side-by-side comparison of configs and results)."""
        path = self.dir / "run.json"
        meta = json.loads(path.read_text()) if path.exists() else {}
        meta["summary"] = summary
        meta["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        path.write_text(json.dumps(meta, indent=2, default=str) + "\n")
        if self._tb is not None:
            flat = flatten(meta.get("config", {}))
            hparams = {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in flat.items()}
            results = {f"hparam/{k}": v for k, v in summary.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            self._tb.add_hparams(hparams, results, run_name="hparams")
            self._tb.flush()

    def close(self) -> None:
        if self._tb is not None:
            self._tb.close()

    def checkpoint(self, tag: str) -> Path:
        return self.dir / "checkpoints" / f"{tag}.pt"


def flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out


def read_metrics(run_dir: str | Path) -> list[dict]:
    path = Path(run_dir) / "metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_meta(run_dir: str | Path) -> dict:
    path = Path(run_dir) / "run.json"
    return json.loads(path.read_text()) if path.exists() else {}
