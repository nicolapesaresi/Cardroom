import numpy as np
import torch

from briscola import config, runs
from briscola.eval.play import play_match, random_policy
from briscola.eval.report import DEFAULT_PANELS, plot, table
from briscola.train.dmc import DMCTrainer, DEFAULT_CONFIG
from briscola.train.replay import Replay
from cardroom import briscola as br


def test_config_overrides_parse_toml_literals():
    cfg = config.load(DEFAULT_CONFIG, ["model.preset=deepsets_l", "dmc.lr=1e-3", "eval.opponents=['bot']", "new.flag=true"])
    assert cfg["model"]["preset"] == "deepsets_l"
    assert cfg["dmc"]["lr"] == 1e-3
    assert cfg["eval"]["opponents"] == ["bot"]
    assert cfg["new"]["flag"] is True
    assert config.load(DEFAULT_CONFIG) == __import__("tomllib").loads(config.dumps(config.load(DEFAULT_CONFIG)))


def test_random_policy_scores_about_half_against_random():
    r = play_match(random_policy(0), "random", rounds=200, seed=1)
    assert r.wins + r.losses + r.draws == 400
    assert abs(r.score - 0.5) < 4 * r.score_se


def test_replay_ring_keeps_the_newest():
    rp = Replay(10, torch.device("cpu"))
    for start in (0, 6, 12):
        n = 6
        rp.add({"obs": np.zeros((n, br.OBS_SIZE), np.float32), "legal": np.zeros((n, 40), bool),
                "action": np.arange(start, start + n), "outcome": np.zeros(n), "margin": np.zeros(n)})
    assert rp.size == 10 and rp.added == 18
    assert sorted(rp.action.tolist()) == list(range(8, 18))


def test_dmc_smoke_run_learns_and_logs(tmp_path):
    cfg = config.load(DEFAULT_CONFIG, [
        "run.device='cpu'", "model.preset=mlp_s", "model.width=32", "dmc.n_envs=32", "dmc.buffer=4000",
        "dmc.min_buffer=1000", "dmc.batch=64", "dmc.max_decisions=6000", "dmc.log_every=2000",
        "eval.every=3000", "eval.rounds=10", "eval.opponents=['random']", "eval.select=random", "eval.patience=100",
    ])
    run = runs.Run("smoke", tmp_path)
    run.save_config(cfg)
    DMCTrainer(cfg, run).train()
    metrics = runs.read_metrics(run.dir)
    evals = [m for m in metrics if m["kind"] == "eval"]
    trains = [m for m in metrics if m["kind"] == "train" and "q_loss" in m]
    plays = [m for m in metrics if m["kind"] == "selfplay"]
    assert len(evals) >= 3 and trains and plays
    for key in ("score/random", "score_se/random", "value_brier/random", "win_ece/random", "margin_mae/random"):
        assert key in evals[-1]
    for key in ("grad_norm", "decisions_per_s", "collect_share", "replay_ratio"):
        assert key in trains[-1]
    assert 0 <= plays[-1]["draw_rate"] <= 1 and plays[-1]["games"] > 0
    assert run.checkpoint("best").exists() and run.checkpoint("last").exists()
    assert any((run.dir / "tb").iterdir())
    meta = runs.read_meta(run.dir)
    assert meta["summary"]["stopped"] == "max_decisions" and meta["params"] > 0 and "git" in meta
    assert "smoke" in table([run.dir])
    plot([run.dir], tmp_path / "dash.png", DEFAULT_PANELS)
    assert (tmp_path / "dash.png").exists()
    # resume picks up the counters and the elapsed clock
    resumed = DMCTrainer(cfg, runs.Run("smoke", tmp_path, resume=True), resume=True)
    assert resumed.decisions == evals[-1]["decisions"]
    assert resumed.run.elapsed >= evals[-1]["elapsed"]
