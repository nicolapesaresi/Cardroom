"""AZ-ISMCTS training: generational, synchronous.

    uv run python -m briscola.train.az --name az_mlp_s [--set selfplay.margin_weight=0.5 ...]

Each generation k: export net k to ONNX → Rust self-play (leaves batched across games)
→ held-out losses of net k on the new games (before training on them: the overfitting
alarm) → train on a sliding window of generations → evaluate (batched AZ matches vs
reference agents, fixed yardsticks and generation k−1; the raw net without search).
No gating: the latest net always plays. A regression alarm is logged when the selected
score drops more than 2 SE below the best for 2 evaluations in a row.

Targets: policy = root visit distribution of full searches; value = W/D/L of the game
result; auxiliary margin. Suit-permutation augmentation (policy permuted too).
Logged per generation (x = generation): selfplay/, heldout/, train/, eval/.
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import briscola  # noqa: F401  (sets ORT_DYLIB_PATH before the Rust side loads a model)
from cardroom import briscola as br

from .. import config as config_mod
from .. import models
from ..augment import SuitAugmenter
from ..device import pick_device
from ..eval.play import greedy_policy, play_match
from ..export import export
from ..runs import REPO_ROOT, Run
from .dmc import Stats

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "az.toml"
X = "generation"


def wdl_class(outcome: torch.Tensor) -> torch.Tensor:
    return (1 - outcome).round().long()  # +1/0/−1 → win/draw/loss = 0/1/2


def match_score(g: dict) -> tuple[float, float, float, dict]:
    """Player A's (score, SE over paired deals, mean margin, W/D/L rates) from a games dict."""
    a = np.where(g["a_seat"] == 0, g["points0"], g["points1"])
    margin = 2 * a - 120
    per_game = np.sign(margin) * 0.5 + 0.5
    rounds = len(per_game) // 2
    per_round = per_game[: 2 * rounds].reshape(rounds, 2).mean(1)
    se = per_round.std(ddof=1) / math.sqrt(rounds) if rounds > 1 else float("nan")
    n = len(margin)
    return float(per_game.mean()), float(se), float(margin.mean()), {
        "win_rate": float((margin > 0).sum() / n), "draw_rate": float((margin == 0).sum() / n)}


class Window:
    """Samples of the last `size` generations, on the training device (obs in f16)."""

    def __init__(self, size: int, device: torch.device):
        self.size, self.device = size, device
        self.gens: list[dict[str, torch.Tensor]] = []

    def add(self, s: dict) -> None:
        self.gens.append({
            "obs": torch.from_numpy(s["obs"]).to(self.device, torch.float16),
            "legal": torch.from_numpy(s["legal"]).to(self.device),
            "policy": torch.from_numpy(s["policy"]).to(self.device),
            "outcome": torch.from_numpy(s["outcome"]).to(self.device),
            "margin": torch.from_numpy(s["margin"]).to(self.device),
        })
        self.gens = self.gens[-self.size:]
        self._cat = {k: torch.cat([g[k] for g in self.gens]) for k in self.gens[0]}

    def __len__(self) -> int:
        return len(self._cat["outcome"]) if self.gens else 0

    def sample(self, batch: int, gen: torch.Generator) -> dict[str, torch.Tensor]:
        idx = torch.randint(len(self), (batch,), device=self.device, generator=gen)
        out = {k: v[idx] for k, v in self._cat.items()}
        out["obs"] = out["obs"].float()
        return out


class AZTrainer:
    def __init__(self, cfg: dict, run: Run, resume: bool = False):
        self.cfg, self.run = cfg, run
        self.sp, self.t, self.e = cfg["selfplay"], cfg["train"], cfg["eval"]
        self.seed = cfg["run"].get("seed", 0)
        torch.manual_seed(self.seed)
        self.device = pick_device(cfg["run"].get("device", "auto"))
        self.gen_rng = torch.Generator(device=self.device).manual_seed(self.seed)
        self.amp = cfg["run"].get("amp", "none") == "bf16"
        self.model_cfg = models.resolve(cfg["model"])
        self.model = models.build(self.model_cfg).to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.t["lr"], weight_decay=self.t.get("weight_decay", 0.0))
        self.augment = SuitAugmenter(self.device) if self.t.get("augment", True) else None
        self.window = Window(self.t["window"], self.device)
        self.generation = 0
        self.total_games = 0
        self.updates = 0
        self.best_score, self.best_gen, self.since_best = -math.inf, 0, 0
        self.below_best = 0
        self.elo = 0.0
        self.best_metric = self.e["select"]
        self.last_eval: dict = {}
        if resume and run.checkpoint("last").exists():
            self._load(run.checkpoint("last"))
        run.save_meta(cfg, model=self.model_cfg, params=models.n_params(self.model), device=str(self.device), trainer="az")

    # ---- checkpoints -------------------------------------------------------------
    COUNTERS = ("generation", "total_games", "updates", "best_score", "best_gen", "since_best", "below_best", "elo",
                "best_metric")

    def _state(self) -> dict:
        return {"model": self.model.state_dict(), "model_cfg": self.model_cfg, "optimizer": self.opt.state_dict(),
                **{k: getattr(self, k) for k in self.COUNTERS}}

    def _load(self, path: Path) -> None:
        s = torch.load(path, map_location=self.device)
        self.model.load_state_dict(s["model"])
        self.opt.load_state_dict(s["optimizer"])
        select = self.best_metric
        for k in self.COUNTERS:
            setattr(self, k, s.get(k, "bot" if k == "best_metric" else getattr(self, k)))
        for group in self.opt.param_groups:  # the config wins over the saved optimizer settings
            group["lr"] = self.t["lr"]
            group["weight_decay"] = self.t.get("weight_decay", 0.0)
        if self.best_metric != select:  # selection metric changed: best / patience / alarm restart
            print(f"selection metric {self.best_metric} → {select}: best score and patience reset")
            self.best_metric, self.best_score, self.best_gen, self.since_best, self.below_best = select, -math.inf, 0, 0, 0
        print(f"resumed from {path} at generation {self.generation}, lr {self.t['lr']} (replay window starts empty)")

    def onnx(self, generation: int) -> Path:
        return self.run.dir / "onnx" / f"gen_{generation:04d}.onnx"

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp)

    # ---- one generation ------------------------------------------------------------
    def self_play(self, net: Path) -> dict:
        sp = self.sp
        t = time.time()
        s, g = br.self_play(
            str(net), sp["games"], seed=self.seed * 1_000_003 + self.generation,
            full_sims=sp["full_sims"], fast_sims=sp["fast_sims"], p_full=sp["p_full"], temp_plies=sp["temp_plies"],
            temperature=sp["temperature"], c_puct=sp["c_puct"], margin_weight=sp["margin_weight"],
            prior_evals=sp["prior_evals"], dirichlet_alpha=sp["dirichlet_alpha"], dirichlet_eps=sp["dirichlet_eps"],
            batch=sp["batch"])
        dt = time.time() - t
        self.total_games += len(g["game"])
        diff = g["points0"] - g["points1"]
        pol = s["policy"]
        entropy = -(pol * np.log(np.clip(pol, 1e-12, 1))).sum(1)
        n_legal = s["legal"].sum(1)
        stats = {
            "games": len(g["game"]), "total_games": self.total_games, "samples": len(s["outcome"]),
            "seconds": dt, "games_per_s": len(g["game"]) / dt, "sims_per_s": g["simulations"].sum() / dt,
            "draw_rate": float((diff == 0).mean()), "abs_margin": float(np.abs(diff).mean()),
            "seat0_score": float((np.sign(diff) * 0.5 + 0.5).mean()),
            "target_entropy": float(entropy[n_legal > 1].mean()),
            "search_overrides_net": float((s["net_best"] != s["search_best"])[n_legal > 1].mean()),
            "net_value_mse": float(((s["net_value"] - s["outcome"]) ** 2).mean()),
            "root_value_mse": float(((s["root_value"] - s["outcome"]) ** 2).mean()),
        }
        self.run.log("selfplay", self.generation, _rounded(stats), x=X)
        print(f"[gen {self.generation}] self-play {stats['games']} games, {stats['samples']} samples in {dt:.0f}s "
              f"({stats['sims_per_s'] / 1e3:.0f}k sims/s); search overrides net {stats['search_overrides_net']:.2f}")
        return s

    def losses(self, b: dict, train: bool) -> dict[str, torch.Tensor]:
        obs, legal, policy = b["obs"], b["legal"], b["policy"]
        if train and self.augment is not None:
            k = self.augment.draw(obs, self.gen_rng)
            obs, legal, policy = self.augment.obs(obs, k), self.augment.cards(legal, k), self.augment.cards(policy, k)
        with self.autocast():
            out = self.model(obs)
        out = models.Heads(*(x.float() for x in out))
        logp = torch.log_softmax(models.masked(out.action, legal), dim=1).masked_fill(~legal, 0.0)
        policy_loss = -(policy * logp).sum(1).mean()
        target_entropy = -(policy * torch.log(policy.clamp_min(1e-12))).sum(1).mean()
        value_loss = F.cross_entropy(out.value, wdl_class(b["outcome"]))
        margin_loss = F.mse_loss(out.margin, b["margin"] / 120.0)
        p = torch.softmax(out.value, 1)
        return {
            "loss": policy_loss + self.t["value_weight"] * value_loss + self.t["margin_aux"] * margin_loss,
            "policy_loss": policy_loss, "policy_kl": policy_loss - target_entropy,
            "value_loss": value_loss, "margin_loss": margin_loss,
            "value_mse": ((p[:, 0] - p[:, 2] - b["outcome"]) ** 2).mean(),
            "policy_acc": (logp.masked_fill(~legal, -1e9).argmax(1) == policy.argmax(1)).float().mean(),
        }

    @torch.no_grad()
    def heldout(self, s: dict) -> None:
        """Net k on generation k's fresh games, before training on them."""
        self.model.eval()
        n = len(s["outcome"])
        idx = np.random.default_rng(self.generation).choice(n, size=min(n, 8192), replace=False)
        b = {k: torch.from_numpy(s[k][idx]).to(self.device) for k in ("obs", "legal", "policy", "outcome", "margin")}
        m = {k: v.item() for k, v in self.losses(b, train=False).items()}
        self.model.train()
        self.run.log("heldout", self.generation, _rounded(m), x=X)
        self.heldout_policy = m["policy_loss"]

    def train_generation(self, n_new: int) -> None:
        updates = max(1, round(self.t["reuse"] * n_new / self.t["batch"]))
        stats = Stats()
        t = time.time()
        self.model.train()
        for i in range(updates):
            b = self.window.sample(self.t["batch"], self.gen_rng)
            ls = self.losses(b, train=True)
            self.opt.zero_grad(set_to_none=True)
            ls["loss"].backward()
            gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.t.get("grad_clip") or float("inf"))
            self.opt.step()
            self.updates += 1
            if i % 10 == 0 or i == updates - 1:
                stats.add({**{k: v.item() for k, v in ls.items()}, "grad_norm": gn.item()})
        rec = {**stats.means(), "updates": self.updates, "updates_this_gen": updates, "window_samples": len(self.window),
               "seconds": time.time() - t, "lr": self.opt.param_groups[0]["lr"]}
        rec["overfit_gap"] = self.heldout_policy - rec["policy_loss"]  # held-out minus train policy loss
        self.run.log("train", self.generation, _rounded(rec), x=X)
        print(f"[gen {self.generation}] trained {updates} updates on {len(self.window)} samples: "
              f"policy {rec['policy_loss']:.3f} (held-out {self.heldout_policy:.3f}), value {rec['value_loss']:.3f}")

    def evaluate(self, net: Path, previous: Path | None) -> bool:
        e = self.e
        m: dict = {}
        t = time.time()
        kw = dict(sims=e["sims"], seed=e["seed"], c_puct=self.sp["c_puct"], margin_weight=self.sp["margin_weight"],
                  prior_evals=self.sp["prior_evals"], batch=self.sp["batch"])
        for opp in e["opponents"]:
            self._score(m, f"az/{opp}", br.az_match(str(net), e["rounds"], opponent=opp, **kw))
        for y in e.get("yardsticks", []):
            path = REPO_ROOT / y
            if path.exists():
                self._score(m, f"az/{path.stem}", br.az_match(str(net), e["rounds"], opponent=f"net:{path}", **kw))
        if e.get("previous", True) and previous is not None:
            self._score(m, "az/previous", br.az_match(str(net), e["rounds"], opponent_model=str(previous), **kw))
            s = min(max(m["score/az/previous"], 1e-3), 1 - 1e-3)
            self.elo += 400 * math.log10(s / (1 - s))
            m["elo_chain"] = self.elo
        self.model.eval()
        for opp in e.get("raw", []):
            r = play_match(greedy_policy(self.model, self.device), opp, e["rounds"], seed=e["seed"])
            m[f"score/raw/{opp}"], m[f"score_se/raw/{opp}"], m[f"margin/raw/{opp}"] = r.score, r.score_se, r.avg_margin
        self.model.train()
        m["eval_seconds"] = time.time() - t

        key = f"score/az/{e['select']}"
        score, se = m[key], m[key.replace("score/", "score_se/")]
        light = {"model": self.model.state_dict(), "model_cfg": self.model_cfg, "generation": self.generation}
        if score > self.best_score:
            self.best_score, self.best_gen, self.since_best = score, self.generation, 0
            torch.save(light, self.run.checkpoint("best"))
        else:
            self.since_best += 1
        self.below_best = self.below_best + 1 if score < self.best_score - 2 * se else 0
        m.update({"best": self.best_score, "best_generation": self.best_gen, "since_best": self.since_best,
                  "regression_alarm": int(self.below_best >= 2)})
        self.last_eval = self.run.log("eval", self.generation, _rounded(m), x=X)
        scores = "  ".join(f"{k[6:]} {v:.3f}" for k, v in m.items() if k.startswith("score/"))
        print(f"[gen {self.generation}] eval ({m['eval_seconds']:.0f}s): {scores}")
        if m["regression_alarm"]:
            print(f"[gen {self.generation}] REGRESSION ALARM: {key} {score:.3f} is > 2 SE below best {self.best_score:.3f} twice in a row")
        return self.since_best < self.e["patience"]

    def _score(self, m: dict, name: str, g: dict) -> None:
        score, se, margin, rates = match_score(g)
        m[f"score/{name}"], m[f"score_se/{name}"], m[f"margin/{name}"] = score, se, margin
        m[f"win_rate/{name}"], m[f"draw_rate/{name}"] = rates["win_rate"], rates["draw_rate"]

    # ---- main loop -----------------------------------------------------------------
    def train(self) -> None:
        print(f"device {self.device}, model {self.model_cfg} ({models.n_params(self.model):,} params) → {self.run.dir}")
        stopped = "max_generations"
        previous = self.onnx(self.generation - 1) if self.generation > 0 else None
        try:
            while self.generation < self.t["max_generations"]:
                net = export(self.model, self.onnx(self.generation))
                self.model.to(self.device)
                if self.generation % self.e["every"] == 0:
                    if not self.evaluate(net, previous if previous and previous.exists() else None):
                        stopped = "patience"
                        print(f"stop: no AZ improvement vs {self.e['select']} in {self.e['patience']} evaluations")
                        break
                s = self.self_play(net)
                self.heldout(s)
                self.window.add(s)
                self.train_generation(len(s["outcome"]))
                previous = net
                self.generation += 1
                torch.save(self._state(), self.run.checkpoint("last"))
                torch.save({"model": self.model.state_dict(), "model_cfg": self.model_cfg, "generation": self.generation},
                           self.run.checkpoint(f"gen_{self.generation:04d}"))
        except KeyboardInterrupt:
            stopped = "interrupted"
            print("interrupted: writing the summary")
        finally:
            self.run.finish(self.summary(stopped))
            self.run.close()

    def summary(self, stopped: str) -> dict:
        s = {"stopped": stopped, "generations": self.generation, "games": self.total_games, "updates": self.updates,
             "hours": round(self.run.elapsed / 3600, 3), "params": models.n_params(self.model),
             "best_score": self.best_score, "best_generation": self.best_gen, "elo_chain": self.elo}
        for k, v in self.last_eval.items():
            if k.startswith(("score/", "margin/")):
                s[f"last_{k}"] = v
        return s


def _rounded(d: dict) -> dict:
    return {k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, np.integer) else v)
            for k, v in d.items()}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name: runs/<name>/")
    ap.add_argument("--config", default=None, help="default: configs/az.toml; on --resume the run's own config.toml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config key (dotted)")
    ap.add_argument("--runs", default=None, help="runs root (default: <repo>/runs)")
    ap.add_argument("--resume", action="store_true", help="continue runs/<name>/ from its last checkpoint")
    args = ap.parse_args(argv)
    run = Run(args.name, args.runs, resume=args.resume)
    base = args.config or (run.dir / "config.toml" if args.resume and (run.dir / "config.toml").exists() else DEFAULT_CONFIG)
    cfg = config_mod.load(base, args.set)
    print(f"config {base} + {args.set}")
    run.save_config(cfg)
    AZTrainer(cfg, run, resume=args.resume).train()


if __name__ == "__main__":
    main()
