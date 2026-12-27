"""Belief models: heads, loss/metrics, export, augmentation and the trainer (A and B)."""
import numpy as np
import pytest
import torch

from briscola import belief, config, models, runs
from briscola.augment import SuitAugmenter
from briscola.export import export
from briscola.train.belief import DEFAULT_CONFIG, BeliefTrainer
from cardroom import briscola as br


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """A tiny AZ network, its checkpoint and ONNX, and two chunks of its self-play."""
    torch.manual_seed(0)
    d = tmp_path_factory.mktemp("belief")
    cfg = models.resolve({"preset": "mlp_s", "width": 32})
    net = models.build(cfg).eval()
    torch.save({"model": net.state_dict(), "model_cfg": cfg}, d / "trunk.pt")
    onnx = export(net, d / "trunk.onnx")
    (d / "data").mkdir()
    for k in range(3):
        s, _ = br.self_play(str(onnx), 8, seed=k, full_sims=8, fast_sims=4, p_full=1.0, batch=4)
        np.savez_compressed(d / "data" / f"chunk_{k:04d}.npz", obs=s["obs"].astype(np.float16),
                            opp_hand=s["opp_hand"], ply=s["ply"])
    return d


def batch(data):
    z = np.load(data / "data" / "chunk_0000.npz")
    return (torch.from_numpy(z["obs"]).float(), torch.from_numpy(z["opp_hand"]), torch.from_numpy(z["ply"]))


@pytest.mark.parametrize("preset", ["mlp_s", "deepsets_s", "transformer_s"])
def test_belief_head_is_optional(preset):
    obs = torch.zeros(3, br.OBS_SIZE)
    assert models.build({"preset": preset}).eval()(obs).belief is None
    assert models.build({"preset": preset, "belief": True}).eval()(obs).belief.shape == (3, br.N_CARDS)


def test_uniform_is_the_baseline_and_truth_is_perfect(data):
    obs, opp, ply = batch(data)
    unseen = belief.unseen_mask(obs)
    assert (opp & unseen).any() and (unseen & ~opp).any()
    u = belief.uniform_probs(unseen, opp)
    m = belief.metrics(u, obs, opp, ply)
    assert m["bce_ratio/all"] == pytest.approx(1.0) and m["size_mae"] < 1e-5
    truth = (opp & unseen).float()
    m = belief.metrics(truth, obs, opp, ply)
    assert m["bce/all"] < 1e-4 and m["true_mass"] == pytest.approx(1.0)
    # loss ignores everything but unseen cards: changing logits elsewhere changes nothing
    logits = torch.randn(opp.shape)
    a = belief.losses(logits, obs, opp)["bce"]
    b = belief.losses(torch.where(unseen, logits, torch.full_like(logits, 50.0)), obs, opp)["bce"]
    assert torch.allclose(a, b)


def test_augmentation_keeps_labels_on_unseen_cards(data):
    obs, opp, _ = batch(data)
    aug = SuitAugmenter(torch.device("cpu"))
    k = aug.draw(obs)
    o2, l2 = aug.obs(obs, k), aug.cards(opp, k)
    assert l2.dtype == torch.bool and torch.equal(l2.sum(1), opp.sum(1))
    hidden = lambda o, lab: (lab & belief.unseen_mask(o)).sum(1)  # noqa: E731
    assert torch.equal(hidden(o2, l2), hidden(obs, opp))


def test_export_adds_a_belief_output_rust_still_reads(tmp_path, data):
    torch.manual_seed(1)
    m = models.build({"preset": "mlp_s", "width": 32, "belief": True}).eval()
    path = export(m, tmp_path / "b.onnx")
    obs = batch(data)[0][:16]
    action, _, _ = br.Net(str(path)).evaluate(obs.numpy())
    assert np.allclose(action, m(obs).action.detach().numpy(), atol=1e-5)
    import onnx  # noqa: PLC0415

    assert [o.name for o in onnx.load(str(path)).graph.output] == ["action", "value", "margin", "belief"]


@pytest.mark.parametrize("mode", ["head", "net"])
def test_trainer_smoke(tmp_path, data, mode):
    cfg = config.load(DEFAULT_CONFIG, [
        "run.device='cpu'", f"data.dirs=['{data / 'data'}']", "data.heldout_chunks=1",
        f"model.mode={mode}", f"model.trunk='{data / 'trunk.pt'}'", f"model.trunk_onnx='{data / 'trunk.onnx'}'",
        "model.preset=mlp_s", "train.batch=32", "train.max_steps=6", "train.eval_every=2"])
    run = runs.Run(mode, tmp_path)
    run.save_config(cfg)
    t = BeliefTrainer(cfg, run)
    if mode == "head":
        assert all(p.requires_grad == n.startswith("belief.") for n, p in t.model.named_parameters())
    t.train()
    m = [r for r in runs.read_metrics(run.dir) if r["kind"] == "belief"]
    assert len(m) == 3 and "heldout/bce_ratio/early" in m[-1] and "train/size_penalty" in m[-1]
    meta = runs.read_meta(run.dir)
    assert meta["summary"]["stopped"] == "max_steps" and (run.dir / "best.onnx").exists()
    if mode == "head":
        assert meta["summary"]["export_action_max_diff"] < 1e-4  # still plays like the trunk


def test_belief_weighted_players_in_matches(tmp_path, data):
    torch.manual_seed(2)
    b = str(export(models.build({"preset": "mlp_s", "width": 32, "belief": True}).eval(), tmp_path / "b.onnx"))
    az = str(data / "trunk.onnx")
    for spec in (f"az:{az}:10:belief={b}", f"az:{az}:10:belief={b}:be=0.5", f"ismcts:50:belief={b}:be=0"):
        g = br.match_games(spec, "random", rounds=3, seed=1)
        assert np.all(g["points0"] + g["points1"] == 120)
    for bad in (f"az:{az}:10:be=0.1", f"az:{az}:10:belief={az}", f"ismcts:50:belief={b}:be=1.5"):
        with pytest.raises(ValueError):
            br.match_games(bad, "random", rounds=1)
