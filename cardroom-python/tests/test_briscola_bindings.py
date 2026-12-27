import numpy as np
import pytest

from cardroom import briscola as br

RNG = np.random.default_rng(0)


def random_legal(legal: np.ndarray) -> np.ndarray:
    """One uniformly random legal card id per row."""
    scores = RNG.random(legal.shape) * legal
    return scores.argmax(axis=1).astype(np.int64)


def play_out(env: br.VecEnv) -> None:
    while not env.done:
        _, obs, legal, _ = env.observe()
        assert obs.shape == (len(legal), br.OBS_SIZE)
        env.step(random_legal(legal))


def test_contract_constants():
    assert br.OBS_SIZE == br.N_CARDS * br.CARD_FEATURES + br.GLOBAL_FEATURES
    assert len(br.CARD_FEATURE_NAMES) == br.CARD_FEATURES
    assert len(br.GLOBAL_FEATURE_NAMES) == br.GLOBAL_FEATURES
    assert br.card_name(0) == "A trump"
    assert br.card_name(39) == "10 s3"


def test_self_play_samples():
    env = br.VecEnv(16, max_games=50)
    play_out(env)
    s = env.drain_samples()
    r = env.drain_results()
    assert len(r["game"]) == 50
    assert np.all(r["points0"] + r["points1"] == 120)
    assert np.all(r["caller_seat"] == -1)
    k = len(s["action"])
    assert k == 50 * 40
    assert s["obs"].shape == (k, br.OBS_SIZE) and s["obs"].dtype == np.float32
    assert s["legal"][np.arange(k), s["action"]].all()
    # each game's two players get opposite outcomes
    per_game = np.bincount(s["game"], weights=s["outcome"])
    assert np.allclose(per_game, 0)
    # drained: nothing left
    assert len(env.drain_samples()["action"]) == 0


def test_paired_games_against_an_agent():
    env = br.VecEnv(8, opponent="random", paired=True, max_games=40)
    play_out(env)
    r = env.drain_results()
    order = np.argsort(r["game"])
    assert np.array_equal(r["caller_seat"][order], np.arange(40) % 2)
    assert len(env.drain_samples()["action"]) == 40 * 20  # caller decisions only


def test_seeded_envs_replay_the_same_games():
    def run(seed):
        rng = np.random.default_rng(1)  # same caller policy
        env = br.VecEnv(8, opponent="ismcts:50", paired=True, max_games=16, seed=seed)
        while not env.done:
            _, _, legal, _ = env.observe()
            env.step((rng.random(legal.shape) * legal).argmax(1).astype(np.int64))
        r = env.drain_results()
        order = np.argsort(r["game"])
        return r["points0"][order], env.drain_samples()["obs"]

    a, b, c = run(5), run(5), run(6)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], c[0])


def test_bad_arguments_raise():
    with pytest.raises(ValueError):
        br.VecEnv(4, opponent="no-such-agent")
    with pytest.raises(ValueError):
        br.VecEnv(4, paired=True)  # pairing needs an opponent
    env = br.VecEnv(2)
    _, _, legal, _ = env.observe()
    illegal = np.array([np.flatnonzero(~row)[0] for row in legal], dtype=np.int64)
    with pytest.raises(ValueError):
        env.step(illegal)


def samples(n_games=20):
    env = br.VecEnv(8, max_games=n_games)
    play_out(env)
    return env.drain_samples()


STATIC = [i for i, n in enumerate(br.CARD_FEATURE_NAMES) if n.startswith(("face_", "suit_")) or n in ("points", "rank")]


@pytest.mark.parametrize("perm", br.NON_TRUMP_PERMUTATIONS)
def test_permutation_is_consistent(perm):
    s = samples()
    obs, legal, cards, _ = br.permute_suits(perm, s["obs"], s["legal"], s["action"])
    k = len(cards)
    # the chosen card is still legal, and the hand location column agrees with the mask
    assert legal[np.arange(k), cards].all()
    table = obs[:, : br.N_CARDS * br.CARD_FEATURES].reshape(k, br.N_CARDS, br.CARD_FEATURES)
    in_hand = table[:, :, br.CARD_FEATURE_NAMES.index("loc_my_hand")] == 1
    assert np.array_equal(in_hand, legal)
    # identity features belong to the row id, so they must not change
    orig = s["obs"][:, : br.N_CARDS * br.CARD_FEATURES].reshape(k, br.N_CARDS, br.CARD_FEATURES)
    assert np.array_equal(table[:, :, STATIC], orig[:, :, STATIC])
    # globals untouched; inverse permutation restores the sample
    assert np.array_equal(obs[:, -br.GLOBAL_FEATURES :], s["obs"][:, -br.GLOBAL_FEATURES :])
    inv = [0] * 4
    for old, new in enumerate(perm):
        inv[new] = old
    back, back_legal, back_cards, _ = br.permute_suits(inv, obs, legal, cards)
    assert np.array_equal(back, s["obs"])
    assert np.array_equal(back_legal, s["legal"])
    assert np.array_equal(back_cards, s["action"])


def test_trump_cannot_be_permuted():
    with pytest.raises(ValueError):
        br.permute_suits((1, 0, 2, 3))
