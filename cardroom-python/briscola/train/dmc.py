"""Deep Monte Carlo (DouZero-style) baseline: Q(observation, card) regressed on the
final result of ε-greedy self-play games. No search, no domain knowledge.

    uv run python -m briscola.train.dmc --name dmc_mlp_s [--config ...] [--set model.preset=mlp_s ...]

Target for every decision: outcome (+1/0/−1) + margin_weight · margin / 120, the
same objective as ISMCTS (win first, then points). The value/margin heads get an
auxiliary loss (W/D/L cross-entropy, margin regression) for calibration monitoring.

Logged (JSONL + TensorBoard, x = decisions collected; see `briscola.runs`):
  train/  losses, grad norm, Q statistics, throughput and time split, replay state
  selfplay/  draw rate, |margin|, seat-0 win rate, exploration rate, game length
  eval/  per opponent: score ± SE, W/D/L, margin, value calibration on those games
"""
import argparse
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cardroom import briscola as br

from .. import config as config_mod
from .. import models
from ..augment import SuitAugmenter
from ..device import pick_device
from ..eval.play import greedy_policy, play_match
from ..eval.value import calibration_curve, value_metrics
from ..runs import Run
from .replay import Replay

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "dmc.toml"


def epsilon_greedy(
    q: torch.Tensor, legal: torch.Tensor, eps: float, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """(card ids, explored mask)."""
    greedy = models.masked(q, legal).argmax(dim=1)
    noise = torch.rand(legal.shape, device=legal.device, generator=gen) * legal
    random = noise.argmax(dim=1)
    explore = torch.rand(len(q), device=legal.device, generator=gen) < eps
    return torch.where(explore, random, greedy), explore


def value_targets(outcome: torch.Tensor) -> torch.Tensor:
    """+1/0/−1 → class 0 (win) / 1 (draw) / 2 (loss)."""
    return (1 - outcome).round().long()


class Stats:
    """Accumulates scalars between log points; `means()` averages and resets."""

    def __init__(self) -> None:
        self.sums: dict[str, float] = defaultdict(float)
        self.counts: dict[str, int] = defaultdict(int)

    def add(self, values: dict[str, float], weight: int = 1) -> None:
        for k, v in values.items():
            self.sums[k] += v * weight
            self.counts[k] += weight

    def means(self) -> dict[str, float]:
        out = {k: self.sums[k] / self.counts[k] for k in self.sums if self.counts[k]}
        self.sums.clear()
        self.counts.clear()
        return out


class DMCTrainer:
    def __init__(self, cfg: dict, run: Run, resume: bool = False):
        self.cfg = cfg
        self.run = run
        d, e = cfg["dmc"], cfg["eval"]
        self.d, self.e = d, e
        seed = cfg["run"].get("seed", 0)
        torch.manual_seed(seed)
        self.device = pick_device(cfg["run"].get("device", "auto"))
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        amp = cfg["run"].get("amp", "none")
        if amp not in ("none", "bf16"):
            raise ValueError(f"run.amp must be 'none' or 'bf16', not {amp!r}")
        self.amp = amp == "bf16"

        self.model_cfg = models.resolve(cfg["model"])
        self.model = models.build(self.model_cfg).to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=d["lr"], weight_decay=d.get("weight_decay", 0.0))
        self.augment = SuitAugmenter(self.device) if d.get("augment", True) else None
        self.replay = Replay(d["buffer"], self.device)
        self.env = br.VecEnv(d["n_envs"], seed=seed)

        self.decisions = 0  # collected
        self.updates = 0
        self.evals = 0
        self.best_score = -math.inf
        self.best_decisions = 0
        self.since_best = 0
        self.last_eval: dict = {}
        self.train_stats, self.play_stats = Stats(), Stats()
        self.time_collect = self.time_update = 0.0
        if resume and run.checkpoint("last").exists():
            self._load(run.checkpoint("last"))
        run.save_meta(cfg, model=self.model_cfg, params=models.n_params(self.model), device=str(self.device), trainer="dmc")

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp)

    # ---- checkpoints -------------------------------------------------------------
    COUNTERS = ("decisions", "updates", "evals", "best_score", "best_decisions", "since_best")

    def _state(self) -> dict:
        return {"model": self.model.state_dict(), "model_cfg": self.model_cfg, "optimizer": self.opt.state_dict(),
                **{k: getattr(self, k) for k in self.COUNTERS}}

    def _load(self, path: Path) -> None:
        s = torch.load(path, map_location=self.device)
        self.model.load_state_dict(s["model"])
        self.opt.load_state_dict(s["optimizer"])
        for k in self.COUNTERS:
            setattr(self, k, s.get(k, getattr(self, k)))
        print(f"resumed from {path} at {self.decisions:,} decisions")

    # ---- acting --------------------------------------------------------------------
    @torch.no_grad()
    def collect_step(self) -> int:
        t = time.time()
        _, obs, legal, _ = self.env.observe()
        o = torch.from_numpy(obs).to(self.device)
        l = torch.from_numpy(legal).to(self.device)
        with self.autocast():
            q = self.model(o).action.float()
        actions, explored = epsilon_greedy(q, l, self.d["epsilon"], self.gen)
        self.env.step(actions.cpu().numpy())
        self.play_stats.add({"explore_rate": explored.float().mean().item()}, len(obs))
        n = self.replay.add(self.env.drain_samples())
        self._game_stats(self.env.drain_results())
        self.time_collect += time.time() - t
        return n

    def _game_stats(self, r: dict) -> None:
        n = len(r["game"])
        if n == 0:
            return
        diff = r["points0"] - r["points1"]
        self.play_stats.add({
            "draw_rate": float((diff == 0).mean()),
            "seat0_score": float((np.sign(diff) * 0.5 + 0.5).mean()),
            "abs_margin": float(np.abs(diff).mean()),
        }, n)

    # ---- learning ------------------------------------------------------------------
    def update(self) -> None:
        t = time.time()
        b = self.replay.sample(self.d["batch"], self.gen)
        obs, legal, action = b["obs"], b["legal"], b["action"]
        if self.augment is not None:
            obs, legal, action = self.augment(obs, legal, action, self.gen)
        with self.autocast():
            out = self.model(obs)
        out = models.Heads(*(x.float() if x is not None else None for x in out))
        target = b["outcome"] + self.d["margin_weight"] * b["margin"] / 120.0
        q = out.action.gather(1, action[:, None]).squeeze(1)
        q_loss = F.mse_loss(q, target)
        v_loss = F.cross_entropy(out.value, value_targets(b["outcome"]))
        m_loss = F.mse_loss(out.margin, b["margin"] / 120.0)
        loss = q_loss + self.d.get("aux_weight", 0.25) * (v_loss + m_loss)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.d.get("grad_clip") or float("inf"))
        self.opt.step()
        self.updates += 1
        if self.updates % self.d.get("stats_every", 10) == 0:  # .item() syncs the device: sample it
            with torch.no_grad():
                top2 = models.masked(out.action, legal).topk(2, dim=1).values
                multi = legal.sum(1) > 1
                gap = (top2[:, 0] - top2[:, 1])[multi].mean()
                self.last_q = q.detach()
                self.train_stats.add({
                    "loss": loss.item(), "q_loss": q_loss.item(), "v_loss": v_loss.item(), "m_loss": m_loss.item(),
                    "grad_norm": grad_norm.item(), "q_mean": q.mean().item(), "q_std": q.std().item(),
                    "target_mean": target.mean().item(), "q_gap_top2": gap.item(),
                })
        self.time_update += time.time() - t

    # ---- evaluation ----------------------------------------------------------------
    def evaluate(self) -> bool:
        """Plays the reference opponents; returns False when the stop rule fires."""
        self.model.eval()
        policy = greedy_policy(self.model, self.device)
        metrics: dict = {}
        t = time.time()
        for opp in self.e["opponents"]:
            r = play_match(policy, opp, self.e["rounds"], seed=self.e.get("seed", 12345), record=True)
            games = r.wins + r.losses + r.draws
            metrics.update({
                f"score/{opp}": r.score, f"score_se/{opp}": r.score_se, f"margin/{opp}": r.avg_margin,
                f"win_rate/{opp}": r.wins / games, f"draw_rate/{opp}": r.draws / games,
            })
            with torch.no_grad():
                vm = value_metrics(self.model, self.device, r.samples)
            metrics.update({f"{k}/{opp}": v for k, v in vm.items()})
            if opp == self.e["select"]:
                self._reliability_figure(r.samples, opp)
        metrics["eval_seconds"] = time.time() - t
        self.model.train()

        self.evals += 1
        score = metrics[f"score/{self.e['select']}"]
        torch.save(self._state(), self.run.checkpoint("last"))
        light = {"model": self.model.state_dict(), "model_cfg": self.model_cfg, "decisions": self.decisions}
        if self.e.get("keep_all", True):
            torch.save(light, self.run.checkpoint(f"d{self.decisions:011d}"))
        if score > self.best_score + self.e.get("min_delta", 0.0):
            self.best_score, self.best_decisions, self.since_best = score, self.decisions, 0
            torch.save(light, self.run.checkpoint("best"))
        else:
            self.since_best += 1
        metrics.update({"best": self.best_score, "since_best": self.since_best})
        self.last_eval = self.run.log("eval", self.decisions, {k: _round(v) for k, v in metrics.items()})
        if hasattr(self, "last_q"):
            self.run.histogram("train/q_chosen", self.decisions, self.last_q.float().cpu())
        scores = "  ".join(f"{o} {metrics[f'score/{o}']:.3f}±{metrics[f'score_se/{o}']:.3f}" for o in self.e["opponents"])
        print(f"[eval {self.evals}] {self.decisions:,} decisions: {scores}  (best {self.best_score:.3f}, {metrics['eval_seconds']:.1f}s)")
        return self.since_best < self.e["patience"]

    @torch.no_grad()
    def _reliability_figure(self, samples: dict, opp: str) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        obs = torch.from_numpy(samples["obs"]).to(self.device)
        p_win = torch.softmax(self.model(obs).value.float(), dim=1)[:, 0].cpu().numpy()
        pred, freq, cnt = calibration_curve(p_win, samples["outcome"] > 0)
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls="--")
        ax.plot(pred, freq, marker="o")
        ax.set_xlabel("predicted win probability")
        ax.set_ylabel("observed win frequency")
        ax.set_title(f"vs {opp} at {self.decisions:,} decisions", fontsize=9)
        self.run.figure(f"eval/reliability/{opp}", self.decisions, fig)
        plt.close(fig)

    # ---- main loop -----------------------------------------------------------------
    def _log_train(self, since: tuple[float, int, int, float, float]) -> None:
        t0, n0, u0, c0, up0 = since
        dt = time.time() - t0
        rec = {
            "decisions_per_s": (self.decisions - n0) / dt,
            "updates_per_s": (self.updates - u0) / dt,
            "collect_share": (self.time_collect - c0) / dt,
            "update_share": (self.time_update - up0) / dt,
            "updates": self.updates,
            "replay_size": self.replay.size,
            "replay_ratio": self.updates * self.d["batch"] / max(self.decisions, 1),
            "lr": self.opt.param_groups[0]["lr"],
            **self.train_stats.means(),
        }
        self.run.log("train", self.decisions, {k: _round(v) for k, v in rec.items()})
        play = self.play_stats.means()
        play["games"] = self.env.games_finished
        self.run.log("selfplay", self.decisions, {k: _round(v) for k, v in play.items()})
        loss = f"q_loss {rec['q_loss']:.4f}" if "q_loss" in rec else "warming up"
        print(f"{self.decisions:,} decisions, {self.updates:,} updates, {rec['decisions_per_s']:,.0f}/s, {loss}")

    def train(self) -> None:
        d = self.d
        print(f"device {self.device}, model {self.model_cfg} ({models.n_params(self.model):,} params) → {self.run.dir}")
        self.model.train()
        next_eval = (self.decisions // self.e["every"] + 1) * self.e["every"]
        next_log = self.decisions + d["log_every"]
        pending_updates = 0.0
        since = (time.time(), self.decisions, self.updates, self.time_collect, self.time_update)
        stopped = "max_decisions"
        try:
            if self.decisions == 0 and self.e.get("at_start", True):
                self.evaluate()
            while self.decisions < d["max_decisions"]:
                new = self.collect_step()
                self.decisions += new
                if self.replay.size >= d["min_buffer"]:
                    pending_updates += new / d["decisions_per_update"]
                    while pending_updates >= 1:
                        self.update()
                        pending_updates -= 1
                if self.decisions >= next_log:
                    self._log_train(since)
                    since = (time.time(), self.decisions, self.updates, self.time_collect, self.time_update)
                    next_log += d["log_every"]
                if self.decisions >= next_eval:
                    next_eval += self.e["every"]
                    if not self.evaluate():
                        stopped = "patience"
                        print(f"stop: no improvement vs {self.e['select']} in {self.e['patience']} evaluations")
                        break
            else:
                self.evaluate()
        except KeyboardInterrupt:
            stopped = "interrupted"
            print("interrupted: writing the summary")
        finally:
            self.run.finish(self.summary(stopped))
            self.run.close()

    def summary(self, stopped: str) -> dict:
        s = {
            "stopped": stopped,
            "decisions": self.decisions,
            "updates": self.updates,
            "hours": round(self.run.elapsed / 3600, 3),
            "params": models.n_params(self.model),
            "best_score": self.best_score,
            "best_decisions": self.best_decisions,
        }
        for k, v in self.last_eval.items():
            if k.startswith(("score/", "margin/", "value_brier/")):
                s[f"last_{k}"] = v
        return s


def _round(v):
    return round(float(v), 5) if isinstance(v, (float, np.floating)) else v


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name: runs/<name>/")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config key (dotted)")
    ap.add_argument("--runs", default=None, help="runs root (default: <repo>/runs)")
    ap.add_argument("--resume", action="store_true", help="continue runs/<name>/ from its last checkpoint")
    args = ap.parse_args(argv)

    cfg = config_mod.load(args.config, args.set)
    run = Run(args.name, args.runs, resume=args.resume)
    run.save_config(cfg)
    DMCTrainer(cfg, run, resume=args.resume).train()


if __name__ == "__main__":
    main()
