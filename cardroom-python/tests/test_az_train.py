from briscola import config, runs
from briscola.eval.report import plot, table
from briscola.train.az import DEFAULT_CONFIG, AZTrainer


OVERRIDES = [
    "run.device='cpu'", "model.preset=mlp_s", "model.width=32",
    "selfplay.games=12", "selfplay.full_sims=16", "selfplay.fast_sims=4", "selfplay.batch=4",
    "train.max_generations=3", "train.batch=32",
    "eval.rounds=4", "eval.sims=8", "eval.opponents=['random']", "eval.yardsticks=[]",
    "eval.raw=['random']", "eval.select=random", "eval.patience=100",
]


def test_az_smoke_run_logs_every_generation(tmp_path):
    cfg = config.load(DEFAULT_CONFIG, OVERRIDES)
    run = runs.Run("az", tmp_path)
    run.save_config(cfg)
    AZTrainer(cfg, run).train()
    m = runs.read_metrics(run.dir)
    kinds = {k: [r for r in m if r["kind"] == k] for k in ("selfplay", "heldout", "train", "eval")}
    assert [r["generation"] for r in kinds["selfplay"]] == [0, 1, 2]
    assert len(kinds["heldout"]) == 3 and len(kinds["train"]) == 3 and len(kinds["eval"]) == 3
    ev = kinds["eval"][-1]
    for key in ("score/az/random", "score_se/az/random", "score/az/previous", "elo_chain", "score/raw/random"):
        assert key in ev
    assert "score/az/previous" not in kinds["eval"][0]  # generation 0 has no predecessor
    for key in ("policy_loss", "policy_kl", "value_loss", "overfit_gap", "grad_norm"):
        assert key in kinds["train"][-1]
    for key in ("sims_per_s", "search_overrides_net", "target_entropy", "net_value_mse"):
        assert key in kinds["selfplay"][-1]
    assert (run.dir / "onnx" / "gen_0002.onnx").exists()
    assert run.checkpoint("best").exists() and run.checkpoint("gen_0003").exists()
    meta = runs.read_meta(run.dir)
    assert meta["summary"]["generations"] == 3 and meta["summary"]["stopped"] == "max_generations"
    assert "az" in table([run.dir])
    plot([run.dir], tmp_path / "d.png", ["eval:score/az/random", "train:policy_loss"], x_key="generation")
    # resume continues from the saved generation
    again = AZTrainer(cfg, runs.Run("az", tmp_path, resume=True), resume=True)
    assert again.generation == 3 and again.best_score > 0
    # new lr and selection metric take effect on resume
    cfg2 = config.load(DEFAULT_CONFIG, [*OVERRIDES, "train.lr=1e-3", "eval.opponents=['random', 'bot']", "eval.select=bot"])
    again = AZTrainer(cfg2, runs.Run("az", tmp_path, resume=True), resume=True)
    assert again.opt.param_groups[0]["lr"] == 1e-3
    assert again.best_metric == "bot" and again.since_best == 0 and again.best_score == float("-inf")


def test_az_with_belief_sampling_and_joint_head(tmp_path):
    cfg = config.load(DEFAULT_CONFIG, OVERRIDES + [
        "model.belief=true", "train.belief_weight=1.0", "belief.sampler=net", "belief.net={width=32}",
        "belief.batch=32", "eval.previous=true", "belief.max_ratio=100.0"])
    run = runs.Run("azb", tmp_path)
    run.save_config(cfg)
    AZTrainer(cfg, run).train()
    m = runs.read_metrics(run.dir)
    sp = [r for r in m if r["kind"] == "selfplay"]
    held = [r for r in m if r["kind"] == "belief"]
    assert len(held) == 3 and "bce_ratio/all" in held[-1] and [r["trained"] for r in held] == [0, 1, 1]
    # B samples a generation only if it beat the uniform guess on the previous one's fresh games
    assert [r["belief_sampling"] for r in sp] == [0] + [r["use_next"] for r in held[:2]]
    assert len([r for r in m if r["kind"] == "belief_train"]) == 3
    assert "belief_bce" in [r for r in m if r["kind"] == "train"][-1]
    assert "belief_bce_ratio/all" in [r for r in m if r["kind"] == "heldout"][-1]
    assert (run.dir / "onnx" / "belief_0003.onnx").exists()
    # resume restores the belief net; a warm start from the run's best checkpoint works too
    again = AZTrainer(cfg, runs.Run("azb", tmp_path, resume=True), resume=True)
    assert again.belief_net.trained and again.generation == 3
    warm = config.load(DEFAULT_CONFIG, OVERRIDES + [f"model.init='{run.checkpoint('best')}'"])
    AZTrainer(warm, runs.Run("warm", tmp_path))


def test_head_sampler(tmp_path):
    cfg = config.load(DEFAULT_CONFIG, OVERRIDES + [
        "model.belief=true", "train.belief_weight=1.0", "belief.sampler=head", "train.max_generations=2"])
    run = runs.Run("azh", tmp_path)
    run.save_config(cfg)
    AZTrainer(cfg, run).train()
    sp = [r for r in runs.read_metrics(run.dir) if r["kind"] == "selfplay"]
    assert [r["belief_sampling"] for r in sp] == [0, 1]


def test_belief_guard_keeps_uniform_sampling(tmp_path):
    cfg = config.load(DEFAULT_CONFIG, OVERRIDES + ["belief.sampler=net", "belief.net={width=32}", "belief.batch=32",
                                                   "belief.max_ratio=0.0", "train.max_generations=2"])
    run = runs.Run("azg", tmp_path)
    run.save_config(cfg)
    AZTrainer(cfg, run).train()
    sp = [r for r in runs.read_metrics(run.dir) if r["kind"] == "selfplay"]
    assert [r["belief_sampling"] for r in sp] == [0, 0]
