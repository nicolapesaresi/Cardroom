"""Belief models over the opponent's hand (samplers A and B of the plan in todo.md).

    python -m briscola.train.belief --name belief_A_mw005 --set model.mode=head
    python -m briscola.train.belief --name belief_B_mw005 --set model.mode=net
    (mw05: --set "data.dirs=['runs/belief_data/mw05']" --set model.trunk=... model.trunk_onnx=...)

mode "head" (A): the AZ checkpoint `model.trunk` with a belief head added; everything
but the head is frozen, so policy and value are unchanged (checked against
`model.trunk_onnx` before training and on the exported network after).
mode "net" (B): a fresh `model.preset` network with a belief head, trained on the belief
loss only (its policy/value outputs are untrained and unused).

Data: `runs/belief_data/<name>/chunk_*.npz`; the last `data.heldout_chunks` of each dir
are held-out games. Loss: BCE per unseen card + size_weight · (Σ p − hidden)²
(`briscola.belief`). Logged per evaluation (metrics.jsonl + TensorBoard, x = samples):
train losses; held-out BCE overall / early / mid / late vs the uniform guess, calibration
(ECE), Σp error, mass on the true cards. Best = lowest held-out BCE; stop after
`train.patience` evaluations without one. Output: checkpoints/best.pt, best.onnx (with the
`belief` output).
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

import briscola  # noqa: F401  (sets ORT_DYLIB_PATH before the Rust side loads a model)
from cardroom import briscola as br

from .. import belief
from .. import config as config_mod
from .. import models
from ..augment import SuitAugmenter
from ..device import pick_device
from ..export import export
from ..runs import REPO_ROOT, Run

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "belief.toml"
KEYS = ("obs", "opp_hand", "ply")


def _path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def load_data(dirs: list[str], heldout_chunks: int, train_chunks: int | None = None) -> tuple[dict, dict]:
    """(train, held-out) numpy dicts: obs f16, opp_hand bool, ply int. `train_chunks`: use only
    the first this many training chunks per dir (data-scaling checks); held-out unchanged."""
    train, held = {k: [] for k in KEYS}, {k: [] for k in KEYS}
    for d in dirs:
        chunks = sorted(_path(d).glob("chunk_*.npz"))
        if len(chunks) <= heldout_chunks:
            raise SystemExit(f"{d}: {len(chunks)} chunks, need more than heldout_chunks={heldout_chunks}")
        for i, c in enumerate(chunks):
            z = np.load(c)
            dest = held if i >= len(chunks) - heldout_chunks else train
            if dest is train and train_chunks is not None and i >= train_chunks:
                continue
            for k in KEYS:
                dest[k].append(z[k])
    return ({k: np.concatenate(v) for k, v in train.items()}, {k: np.concatenate(v) for k, v in held.items()})


class BeliefTrainer:
    def __init__(self, cfg: dict, run: Run):
        self.cfg, self.run = cfg, run
        self.m, self.t, self.d = cfg["model"], cfg["train"], cfg["data"]
        self.seed = cfg["run"].get("seed", 0)
        torch.manual_seed(self.seed)
        self.device = pick_device(cfg["run"].get("device", "auto"))
        self.gen = torch.Generator(device=self.device).manual_seed(self.seed)
        self.amp = cfg["run"].get("amp", "none") == "bf16"
        self.mode = self.m["mode"]
        if self.mode == "head":
            ck = torch.load(_path(self.m["trunk"]), map_location="cpu")
            self.model_cfg = {**models.resolve(ck["model_cfg"]), "belief": True}
            self.model = models.build(self.model_cfg)
            missing, unexpected = self.model.load_state_dict(ck["model"], strict=False)
            assert not unexpected and all(k.startswith("belief.") for k in missing), (missing, unexpected)
            for name, p in self.model.named_parameters():
                p.requires_grad = name.startswith("belief.")
        elif self.mode == "net":
            # [model.net] overrides the preset's keys, e.g. width = 128
            self.model_cfg = {**models.resolve({"preset": self.m["preset"], **self.m.get("net", {})}), "belief": True}
            self.model = models.build(self.model_cfg)
        else:
            raise SystemExit(f"model.mode must be 'head' or 'net', not {self.mode!r}")
        self.model.to(self.device)
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(params, lr=self.t["lr"], weight_decay=self.t.get("weight_decay", 0.0))
        self.augment = SuitAugmenter(self.device) if self.t.get("augment", True) else None

        tr, ho = load_data(self.d["dirs"], self.d.get("heldout_chunks", 2), self.d.get("train_chunks"))
        self.train_data = {k: torch.from_numpy(v).to(self.device) for k, v in tr.items()}
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(ho["ply"]), size=min(len(ho["ply"]), self.d.get("heldout_rows", 200_000)), replace=False)
        self.held = {k: torch.from_numpy(v[idx]).to(self.device) for k, v in ho.items()}
        self.n_train = len(tr["ply"])
        print(f"{self.mode}: {models.n_params(self.model)} params ({sum(p.numel() for p in params)} trained); "
              f"{self.n_train} train / {len(idx)} held-out samples on {self.device}")
        if self.mode == "head" and self.m.get("trunk_onnx"):
            self.check_trunk(_path(self.m["trunk_onnx"]))
        run.save_meta(cfg, model=self.model_cfg, params=models.n_params(self.model),
                      trained_params=sum(p.numel() for p in params), device=str(self.device), trainer="belief",
                      train_samples=self.n_train, heldout_samples=len(idx))
        self.step = 0
        self.best, self.best_step, self.since_best = math.inf, 0, 0

    @torch.no_grad()
    def check_trunk(self, onnx: Path, n: int = 512) -> None:
        """The frozen trunk's policy equals the reference network (the one that played)."""
        obs = self.held["obs"][:n].float()
        action, _, _ = br.Net(str(onnx)).evaluate(obs.cpu().numpy())
        self.model.eval()
        mine = self.model(obs).action.cpu().numpy()
        err = float(np.abs(mine - action).max())
        if err > 1e-3:
            raise SystemExit(f"trunk {self.m['trunk']} does not match {onnx}: max |Δ action| = {err}")
        print(f"trunk matches {onnx.name} (max |Δ action| {err:.1e})")

    def logits(self, obs: torch.Tensor) -> torch.Tensor:
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            return self.model(obs).belief.float()

    def train_step(self) -> dict[str, torch.Tensor]:
        self.model.train()
        idx = torch.randint(self.n_train, (self.t["batch"],), device=self.device, generator=self.gen)
        obs, opp = self.train_data["obs"][idx].float(), self.train_data["opp_hand"][idx]
        if self.augment is not None:
            k = self.augment.draw(obs, self.gen)
            obs, opp = self.augment.obs(obs, k), self.augment.cards(opp, k)
        loss = belief.losses(self.logits(obs), obs, opp, self.t["size_weight"])
        self.opt.zero_grad(set_to_none=True)
        loss["loss"].backward()
        grad = torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], 10.0)
        self.opt.step()
        self.step += 1
        return {k: v.detach() for k, v in loss.items()} | {"grad_norm": grad.detach()}  # no device sync

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        self.model.eval()
        ps = [torch.sigmoid(self.logits(self.held["obs"][i : i + 8192].float()))
              for i in range(0, len(self.held["ply"]), 8192)]
        return belief.metrics(torch.cat(ps), self.held["obs"].float(), self.held["opp_hand"], self.held["ply"])

    def train(self) -> None:
        stopped = "max_steps"
        acc: dict[str, list[torch.Tensor]] = {}
        t0 = time.time()
        try:
            while self.step < self.t["max_steps"]:
                for k, v in self.train_step().items():
                    acc.setdefault(k, []).append(v)
                if self.step % self.t["eval_every"]:
                    continue
                ev = self.evaluate()
                dt = time.time() - t0
                rec = {f"train/{k}": float(torch.stack(v).mean()) for k, v in acc.items()}
                rec |= {f"heldout/{k}": v for k, v in ev.items()}
                rec |= {"steps": self.step, "epochs": self.step * self.t["batch"] / self.n_train,
                        "samples_per_s": self.t["eval_every"] * self.t["batch"] / dt}
                acc, t0 = {}, time.time()
                if ev["bce/all"] < self.best:
                    self.best, self.best_step, self.since_best = ev["bce/all"], self.step, 0
                    torch.save({"model": self.model.state_dict(), "model_cfg": self.model_cfg, "mode": self.mode,
                                "step": self.step}, self.run.checkpoint("best"))
                else:
                    self.since_best += 1
                rec["best_bce"] = self.best
                self.run.log("belief", self.step * self.t["batch"], {k: round(v, 6) for k, v in rec.items()}, x="samples")
                print(f"[{self.step}] train bce {rec['train/bce']:.4f}, held-out bce {ev['bce/all']:.4f} "
                      f"(uniform {ev['uniform_bce/all']:.4f}, ratio {ev['bce_ratio/all']:.3f}), ece {ev['ece']:.3f}, "
                      f"true mass {ev['true_mass']:.3f} (uniform {ev['uniform_true_mass']:.3f})")
                if self.since_best >= self.t["patience"]:
                    stopped = "patience"
                    break
        except KeyboardInterrupt:
            stopped = "interrupted"
            print("interrupted: writing the summary")
        finally:
            summary = self.finish(stopped)
            self.run.finish(summary)
            self.run.close()

    def finish(self, stopped: str) -> dict:
        summary: dict = {"stopped": stopped, "steps": self.step, "best_step": self.best_step,
                         "hours": round(self.run.elapsed / 3600, 3)}
        best = self.run.checkpoint("best")
        if not best.exists():
            return summary
        self.model.load_state_dict(torch.load(best, map_location=self.device)["model"])
        ev = self.evaluate()
        summary |= {f"best_{k}": round(v, 6) for k, v in ev.items()}
        onnx = export(self.model, self.run.dir / "best.onnx")
        self.model.to(self.device)
        if self.mode == "head" and self.m.get("trunk_onnx"):
            # the exported network plays exactly like the trunk it extends
            obs = self.held["obs"][:512].float().cpu().numpy()
            a, _, _ = br.Net(str(onnx)).evaluate(obs)
            b, _, _ = br.Net(str(_path(self.m["trunk_onnx"]))).evaluate(obs)
            summary["export_action_max_diff"] = float(np.abs(a - b).max())
        print(f"best held-out bce {self.best:.4f} at step {self.best_step}; wrote {onnx}")
        return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name: runs/<name>/")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config key (dotted)")
    ap.add_argument("--runs", default=None, help="runs root (default: <repo>/runs)")
    args = ap.parse_args(argv)
    run = Run(args.name, args.runs)
    cfg = config_mod.load(args.config, args.set)
    print(f"config {args.config} + {args.set}")
    run.save_config(cfg)
    BeliefTrainer(cfg, run).train()


if __name__ == "__main__":
    main()
