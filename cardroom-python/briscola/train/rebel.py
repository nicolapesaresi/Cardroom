"""ReBeL training: generational, synchronous (todo.md, ReBeL plan, step 3).

    uv run python -m briscola.train.rebel --name rebel_mw005 [--set selfplay.margin_weight=0.5 ...]

Each generation k: export value net k → Rust self-play (one CFR search per trick, the net at
the cut; one example per search: the cut before it and the values it found) → held-out
error of net k on the new examples (before training on them) → train on a sliding window.
Every `eval.every` generations: matches vs the reference agents, and the error on a fixed
set of cuts before the last draw whose values are known exactly.

Targets: each possible hand's expected result and margin / 120, for both players (masked
to hands the public state and the other range allow); squared error averaged over an
example's hands, then over examples (each cut counts the same). Suit-permutation augmentation.
Logged per generation (x = generation): selfplay/, heldout/, train/, exact/, eval/.
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

import briscola  # noqa: F401  (sets ORT_DYLIB_PATH before the Rust side loads a model)
from cardroom import briscola as br

from .. import config as config_mod
from ..device import pick_device
from ..models import n_params
from ..models.pbs import CUT_HANDS, PbsValueNet, SuitAugmenter, export_pbs
from ..runs import REPO_ROOT, Run
from .az import _rounded, match_score

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "rebel.toml"
X = "generation"
TRICK_BUCKETS = [(1, 5), (6, 10), (11, 15), (16, 19)]
ALL_HANDS = None  # set per device


def end_deck(sp: dict) -> int | None:
    """Search to the end once at most this many cards are left to draw; < 0: never (runs
    from before the option default to the Rust default)."""
    d = sp.get("end_deck", 2)
    return None if d < 0 else d


def agent_spec(onnx: Path, iterations: int, margin_weight: float, end: int | None = 2) -> str:
    return f"rebel:{onnx}:{iterations}:mw={margin_weight}:end={'off' if end is None else end}"


def resolve(spec: str) -> str:
    """Repo-relative model paths in an agent spec made absolute."""
    from ..eval.ladder import resolve as ladder_resolve
    return ladder_resolve(spec)


class Window:
    """Examples of the last `size` generations, on the training device (f16)."""

    def __init__(self, size: int, device: torch.device):
        self.size, self.device = size, device
        self.gens: list[dict[str, torch.Tensor]] = []

    def add(self, e: dict) -> None:
        self.gens.append(to_device(e, self.device, half=True))
        self.gens = self.gens[-self.size:]
        self._cat = {k: torch.cat([g[k] for g in self.gens]) for k in self.gens[0]}

    def __len__(self) -> int:
        return len(self._cat["trick"]) if self.gens else 0

    def sample(self, batch: int, gen: torch.Generator) -> dict[str, torch.Tensor]:
        idx = torch.randint(len(self), (batch,), device=self.device, generator=gen)
        return {k: (v[idx].float() if v.dtype == torch.float16 else v[idx]) for k, v in self._cat.items()}


def to_device(e: dict, device: torch.device, half: bool = False) -> dict[str, torch.Tensor]:
    out = {}
    for k in ("public", "ranges", "targets", "mask", "trick"):
        t = torch.from_numpy(np.ascontiguousarray(e[k]))
        if half and t.dtype == torch.float32:
            t = t.half()
        out[k] = t.to(device)
    return out


class RebelTrainer:
    def __init__(self, cfg: dict, run: Run, resume: bool = False):
        self.cfg, self.run = cfg, run
        self.sp, self.t, self.e = cfg["selfplay"], cfg["train"], cfg["eval"]
        self.seed = cfg["run"].get("seed", 0)
        torch.manual_seed(self.seed)
        self.device = pick_device(cfg["run"].get("device", "auto"))
        self.gen_rng = torch.Generator(device=self.device).manual_seed(self.seed)
        self.model_cfg = dict(cfg["model"])
        self.model = PbsValueNet(**self.model_cfg).to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.t["lr"], weight_decay=self.t.get("weight_decay", 0.0))
        self.augment = SuitAugmenter(self.device) if self.t.get("augment", True) else None
        self.all_hands = torch.arange(CUT_HANDS, device=self.device)
        self.window = Window(self.t["window"], self.device)
        self.generation, self.examples, self.updates = 0, 0, 0
        self.best_score, self.best_gen, self.since_best = -math.inf, 0, 0
        self.last_eval: dict = {}
        if resume and run.checkpoint("last").exists():
            self._load(run.checkpoint("last"))
        self.exact = self._exact_cuts()
        run.save_meta(cfg, model=self.model_cfg, params=n_params(self.model), device=str(self.device), trainer="rebel")

    # ---- checkpoints -------------------------------------------------------------

    COUNTERS = ("generation", "examples", "updates", "best_score", "best_gen", "since_best")

    def _state(self) -> dict:
        return {"model": self.model.state_dict(), "model_cfg": self.model_cfg, "optimizer": self.opt.state_dict(),
                **{k: getattr(self, k) for k in self.COUNTERS}}

    def _load(self, path: Path) -> None:
        s = torch.load(path, map_location=self.device)
        self.model.load_state_dict(s["model"])
        self.opt.load_state_dict(s["optimizer"])
        for k in self.COUNTERS:
            setattr(self, k, s.get(k, getattr(self, k)))
        for group in self.opt.param_groups:
            group["lr"] = self.t["lr"]
            group["weight_decay"] = self.t.get("weight_decay", 0.0)
        print(f"resumed from {path} at generation {self.generation} (replay window starts empty)")

    def onnx(self, generation: int) -> Path:
        return self.run.dir / "onnx" / f"gen_{generation:04d}.onnx"

    def export(self) -> Path:
        path = export_pbs(self.model, self.onnx(self.generation))
        self.model.to(self.device)
        return path

    def _exact_cuts(self) -> dict:
        path = self.run.dir / "exact_cuts.npz"
        if not path.exists():
            t = time.time()
            e = br.rebel_exact_cuts(self.e["exact_cuts"], seed=self.e["seed"])
            np.savez_compressed(path, **e)
            print(f"{len(e['trick'])} exact cuts in {time.time() - t:.0f}s → {path.name}")
        return dict(np.load(path))

    # ---- losses ------------------------------------------------------------------

    def predict(self, b: dict) -> torch.Tensor:
        """[B, 4, CUT_HANDS]: result and margin of the first player's hands, then the other's."""
        return self.model(b["public"], b["ranges"].flatten(1), self.all_hands).view(-1, 4, CUT_HANDS)

    def losses(self, b: dict, train: bool) -> dict[str, torch.Tensor]:
        if train and self.augment is not None:
            b = dict(b)
            b["public"], b["ranges"], b["targets"], b["mask"] = self.augment(
                self.gen_rng, b["public"], b["ranges"], b["targets"], b["mask"])
        pred = self.predict(b)
        mask = b["mask"].repeat_interleave(2, dim=1).float()  # [B, 4, H]: result, margin per player
        err = (pred - b["targets"]) ** 2 * mask
        # every example counts the same: early cuts have ~700 possible hands, late ones ~10, and
        # averaging over hands would leave the endings (where real values enter) out of the loss
        n = mask[:, 0::2].sum((1, 2)).clamp_min(1)
        result = (err[:, 0::2].sum((1, 2)) / n).mean()
        margin = (err[:, 1::2].sum((1, 2)) / n).mean()
        return {"loss": result + self.t.get("margin_loss", 1.0) * margin, "result_mse": result, "margin_mse": margin}

    @torch.no_grad()
    def errors(self, e: dict, prefix: str = "") -> dict:
        """RMSE of result and margin (points) on examples `e`, overall and by trick."""
        self.model.eval()
        b = to_device(e, self.device)
        pred = torch.cat([self.predict({k: v[i:i + 4096] for k, v in b.items()}) for i in range(0, len(b["trick"]), 4096)])
        self.model.train()
        mask = b["mask"].repeat_interleave(2, dim=1)
        sq = (pred - b["targets"]) ** 2
        out = {}

        def put(name: str, sel: torch.Tensor) -> None:
            m = mask[sel]
            if m.any():
                r, g = sq[sel][:, 0::2][m[:, 0::2]], sq[sel][:, 1::2][m[:, 1::2]]
                out[f"{prefix}result_rmse{name}"] = r.mean().sqrt().item()
                out[f"{prefix}margin_rmse_points{name}"] = g.mean().sqrt().item() * 120
        put("", torch.ones_like(b["trick"], dtype=torch.bool))
        if prefix == "":
            for lo, hi in TRICK_BUCKETS:
                put(f"/tricks_{lo}_{hi}", (b["trick"] >= lo) & (b["trick"] <= hi))
            t = b["targets"][:, 0::2][mask[:, 0::2]]
            out["target_result_std"] = t.std().item()
        return out

    # ---- one generation ------------------------------------------------------------

    def self_play(self, net: Path) -> dict:
        sp = self.sp
        t = time.time()
        e, stats = br.rebel_self_play(str(net), sp["games"], iterations=sp["iterations"], margin_weight=sp["margin_weight"],
                                      explore=sp["explore"], mix=sp["mix"], seed=self.seed * 1_000_003 + self.generation,
                                      end_deck=end_deck(sp))
        dt = time.time() - t
        n = len(e["trick"])
        self.examples += n
        m = e["mask"]
        rec = {"games": sp["games"], "examples": n, "total_examples": self.examples, "seconds": dt,
               "examples_per_hour": n / dt * 3600, "searches_per_s": stats["searches"] / dt,
               "hands_per_example": float(m.sum((1, 2)).mean() / 2),
               "abs_result_target": float(np.abs(e["targets"][:, 0::2][m]).mean())}
        self.run.log("selfplay", self.generation, _rounded(rec), x=X)
        print(f"[gen {self.generation}] self-play {sp['games']} games, {n} examples in {dt:.0f}s "
              f"({rec['examples_per_hour']:.0f}/h)")
        return e

    def train_generation(self, n_new: int) -> dict:
        steps = max(1, round(self.t["reuse"] * n_new / self.t["batch"]))
        t = time.time()
        acc: dict[str, list[float]] = {}
        self.model.train()
        for i in range(steps):
            ls = self.losses(self.window.sample(self.t["batch"], self.gen_rng), train=True)
            self.opt.zero_grad(set_to_none=True)
            ls["loss"].backward()
            gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.t.get("grad_clip") or float("inf"))
            self.opt.step()
            self.updates += 1
            if i % 10 == 0 or i == steps - 1:
                for k, v in {**ls, "grad_norm": gn}.items():
                    v = v.detach() if torch.is_tensor(v) else v
                    acc.setdefault(k, []).append(float(v))
        rec = {**{k: float(np.mean(v)) for k, v in acc.items()}, "steps": steps, "updates": self.updates,
               "window_examples": len(self.window), "seconds": time.time() - t, "lr": self.opt.param_groups[0]["lr"]}
        self.run.log("train", self.generation, _rounded(rec), x=X)
        return rec

    def evaluate(self, net: Path) -> bool:
        e = self.e
        m: dict = {}
        t = time.time()
        me = agent_spec(net, e["iterations"], self.sp["margin_weight"], end_deck(self.sp))
        for opp, name in zip(e["opponents"], e["names"]):
            g = br.match_games(me, resolve(opp), e["rounds"], seed=e["seed"])
            score, se, margin, rates = match_score(g)
            m[f"score/{name}"], m[f"score_se/{name}"], m[f"margin/{name}"] = score, se, margin
            m[f"win_rate/{name}"], m[f"draw_rate/{name}"] = rates["win_rate"], rates["draw_rate"]
        m["eval_seconds"] = time.time() - t
        score = m[f"score/{e['select']}"]
        if score > self.best_score:
            self.best_score, self.best_gen, self.since_best = score, self.generation, 0
            torch.save({"model": self.model.state_dict(), "model_cfg": self.model_cfg, "generation": self.generation},
                       self.run.checkpoint("best"))
        else:
            self.since_best += 1
        m.update({"best": self.best_score, "best_generation": self.best_gen, "since_best": self.since_best})
        self.last_eval = self.run.log("eval", self.generation, _rounded(m), x=X)
        scores = "  ".join(f"{k[6:]} {v:.3f}±{m['score_se/' + k[6:]]:.3f}" for k, v in m.items() if k.startswith("score/"))
        print(f"[gen {self.generation}] eval ({m['eval_seconds']:.0f}s): {scores}")
        return self.since_best < e["patience"]

    # ---- main loop -----------------------------------------------------------------

    def train(self) -> None:
        print(f"device {self.device}, value net {self.model_cfg} ({n_params(self.model):,} params) → {self.run.dir}")
        stopped = "max_generations"
        try:
            while self.generation < self.t["max_generations"]:
                if self.run.elapsed > self.cfg["run"].get("max_hours", math.inf) * 3600:
                    stopped = "max_hours"
                    print("stop: time limit")
                    break
                net = self.export()
                self.run.log("exact", self.generation, _rounded(self.errors(self.exact, prefix="exact_")), x=X)
                if self.generation % self.e["every"] == 0 and self.generation > 0:
                    if not self.evaluate(net):
                        stopped = "patience"
                        print(f"stop: no improvement vs {self.e['select']} in {self.e['patience']} evaluations")
                        break
                ex = self.self_play(net)
                held = self.errors(ex)
                self.run.log("heldout", self.generation, _rounded(held), x=X)
                self.window.add(ex)
                rec = self.train_generation(len(ex["trick"]))
                print(f"[gen {self.generation}] held-out result rmse {held['result_rmse']:.3f}, margin "
                      f"{held['margin_rmse_points']:.1f} pts; trained {rec['steps']} steps (mse {rec['result_mse']:.4f})")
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
        s = {"stopped": stopped, "generations": self.generation, "examples": self.examples, "updates": self.updates,
             "hours": round(self.run.elapsed / 3600, 3), "params": n_params(self.model),
             "best_score": self.best_score, "best_generation": self.best_gen}
        for k, v in self.last_eval.items():
            if k.startswith(("score/", "margin/")):
                s[f"last_{k}"] = v
        return s


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name: runs/<name>/")
    ap.add_argument("--config", default=None, help="default: configs/rebel.toml; on --resume the run's own config.toml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config key (dotted)")
    ap.add_argument("--runs", default=None, help="runs root (default: <repo>/runs)")
    ap.add_argument("--resume", action="store_true", help="continue runs/<name>/ from its last checkpoint")
    args = ap.parse_args(argv)
    run = Run(args.name, args.runs, resume=args.resume)
    base = args.config or (run.dir / "config.toml" if args.resume and (run.dir / "config.toml").exists() else DEFAULT_CONFIG)
    cfg = config_mod.load(base, args.set)
    print(f"config {base} + {args.set}")
    run.save_config(cfg)
    RebelTrainer(cfg, run, resume=args.resume).train()


if __name__ == "__main__":
    main()
