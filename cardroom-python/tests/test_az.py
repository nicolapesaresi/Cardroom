"""AZ-ISMCTS self-play and batched matches through the bindings."""
import numpy as np
import pytest
import torch

from briscola import models
from briscola.export import export
from cardroom import briscola as br


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    torch.manual_seed(0)
    return str(export(models.build({"preset": "mlp_s", "width": 32}).eval(), tmp_path_factory.mktemp("az") / "m.onnx"))


def test_self_play_samples_are_consistent_and_seeded(model_path):
    s, g = br.self_play(model_path, 12, seed=4, full_sims=30, fast_sims=8, batch=4)
    k = len(s["outcome"])
    assert len(g["game"]) == 12 and np.all(g["points0"] + g["points1"] == 120)
    assert s["obs"].shape == (k, br.OBS_SIZE) and s["policy"].shape == (k, br.N_CARDS)
    assert np.allclose(s["policy"].sum(1), 1, atol=1e-5)
    assert np.all(s["policy"][~s["legal"]] == 0)
    assert s["legal"][np.arange(k), s["search_best"]].all() and s["legal"][np.arange(k), s["net_best"]].all()
    assert np.all(np.diff(s["game"]) >= 0)
    assert np.all(s["outcome"] == np.sign(s["margin"]))
    # belief labels: the opponent's true hand, among the cards known in its hand or unseen,
    # and containing every card known to be in its hand
    opp = s["opp_hand"]
    loc = s["obs"][:, : br.N_CARDS * 50].reshape(k, br.N_CARDS, 50)[:, :, :5]  # my hand, opp known, face-up, unseen, played
    assert opp.shape == (k, br.N_CARDS) and opp.dtype == bool and opp.sum(1).max() <= 3
    assert np.all(loc[opp][:, [1, 3]].sum(1) == 1)
    assert np.all(opp[loc[:, :, 1] == 1])
    s2, g2 = br.self_play(model_path, 12, seed=4, full_sims=30, fast_sims=8, batch=7)
    assert np.array_equal(g["points0"], g2["points0"])  # independent of batching
    assert np.array_equal(s["policy"], s2["policy"])


def test_az_match_against_an_agent_is_paired(model_path):
    g = br.az_match(model_path, rounds=6, opponent="random", sims=20, seed=1)
    assert np.array_equal(g["a_seat"], np.arange(12) % 2)
    assert np.all(g["points0"] + g["points1"] == 120)


def test_az_match_against_itself_replays_each_deal(model_path):
    # one simulation = the network's top prior: deterministic, so swapping identical
    # players between seats replays the same game and A scores exactly half
    g = br.az_match(model_path, rounds=8, opponent_model=model_path, sims=1, seed=2)
    a_points = np.where(g["a_seat"] == 0, g["points0"], g["points1"])
    assert np.all(a_points[0::2] + a_points[1::2] == 120)


def test_bad_match_arguments(model_path):
    with pytest.raises(ValueError):
        br.az_match(model_path, rounds=2)
    with pytest.raises(ValueError):
        br.az_match(model_path, rounds=2, opponent="bot", opponent_model=model_path)
    with pytest.raises(ValueError):
        br.self_play(model_path, 2, p_full=1.5)


def test_match_games_between_any_players(model_path):
    g = br.match_games(f"az:{model_path}:10", "random", rounds=4, seed=3)
    assert np.array_equal(g["a_seat"], np.arange(8) % 2) and np.all(g["points0"] + g["points1"] == 120)
    g = br.match_games("cheat-all:200", "ismcts:200", rounds=30, seed=3)
    a = np.where(g["a_seat"] == 0, g["points0"], g["points1"])
    assert (np.sign(a - 60) * 0.5 + 0.5).mean() > 0.55
    for bad in ("az:", "az:/nope.onnx", "cheat-hand:x", f"az:{model_path}:q=1", "nonsense"):
        with pytest.raises(ValueError):
            br.match_games(bad, "random", rounds=1)
