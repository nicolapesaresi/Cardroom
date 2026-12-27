"""Match analytics: tricks rebuilt from the recorded cards agree with the engine."""
import numpy as np

from cardroom import briscola as br
from briscola.eval.match_analysis import analyse


def test_tricks_rebuild_the_engine_points():
    g = br.match_games("bot", "random", 30, seed=3)
    assert g["plays"].shape == (60, 40) and g["seats"].shape == (60, 40)
    assert all(sorted(p) == list(range(40)) for p in g["plays"])
    r = analyse(g)  # asserts every game's points match
    a = np.asarray(g["a_seat"])
    margin = np.where(a == 0, g["points0"] - g["points1"], g["points1"] - g["points0"]).mean()
    assert abs(sum(r["phase"].values()) - margin) < 1e-9
    assert abs(r["a"]["lead_share"] + r["b"]["lead_share"] - 1) < 1e-9
