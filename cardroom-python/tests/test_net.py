"""The Rust inference (used by `net:`/`az:` agents and the search) must match torch."""
import numpy as np
import pytest
import torch

from briscola import models
from briscola.eval.play import greedy_policy, play_match
from briscola.export import export
from cardroom import briscola as br


def real_obs(n_games=8, seed=0):
    env = br.VecEnv(8, max_games=n_games, seed=seed)
    rng = np.random.default_rng(seed)
    while not env.done:
        _, _, legal, _ = env.observe()
        env.step((rng.random(legal.shape) * legal).argmax(1).astype(np.int64))
    s = env.drain_samples()
    return s["obs"], s["legal"]


@pytest.fixture(params=[{"preset": "mlp_s", "width": 64}, {"preset": "transformer_s"}], ids=["mlp", "transformer"])
def exported(request, tmp_path):
    torch.manual_seed(0)
    model = models.build(request.param).eval()
    return model, export(model, tmp_path / "net.onnx")


def test_rust_inference_matches_torch(exported):
    model, path = exported
    obs, _ = real_obs()
    action, wdl, margin = br.Net(str(path)).evaluate(obs)
    with torch.no_grad():
        ref = model(torch.from_numpy(obs))
    assert np.abs(action - ref.action.numpy()).max() < 1e-4
    assert np.abs(wdl - torch.softmax(ref.value, 1).numpy()).max() < 1e-4
    assert np.abs(margin - ref.margin.numpy()).max() < 1e-4
    single = br.Net(str(path)).evaluate(obs[:1])  # batch of one, as in the search
    assert np.abs(single[0] - action[:1]).max() < 1e-4


def test_net_agent_plays_exactly_like_the_torch_policy(exported):
    """Paired deals with seat-fixed draws: if both seats play identically, every deal's two
    games mirror each other, so the match is an exact draw on points."""
    model, path = exported
    r = play_match(greedy_policy(model, torch.device("cpu")), f"net:{path}", rounds=40, seed=3)
    assert r.score == 0.5 and r.avg_margin == 0.0


def test_bad_models_are_rejected(tmp_path):
    (tmp_path / "junk.onnx").write_bytes(b"not a model")
    with pytest.raises(ValueError):
        br.Net(str(tmp_path / "junk.onnx"))
    with pytest.raises(ValueError):
        br.VecEnv(2, opponent=f"net:{tmp_path / 'missing.onnx'}")
