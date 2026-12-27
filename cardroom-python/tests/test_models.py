import numpy as np
import pytest
import torch

from briscola import models
from briscola.augment import OBS_SRC, PERMUTATIONS, SuitAugmenter
from cardroom import briscola as br


def sample_batch(n=64, seed=0):
    env = br.VecEnv(8, max_games=4, seed=seed)
    rng = np.random.default_rng(seed)
    while not env.done:
        _, _, legal, _ = env.observe()
        env.step((rng.random(legal.shape) * legal).argmax(1).astype(np.int64))
    s = env.drain_samples()
    return s["obs"][:n], s["legal"][:n], s["action"][:n]


@pytest.mark.parametrize("preset", list(models.PRESETS))
def test_every_preset_honours_the_contract(preset):
    torch.manual_seed(0)
    model = models.build({"preset": preset})
    obs, legal, _ = sample_batch()
    out = model(torch.from_numpy(obs))
    b = len(obs)
    assert out.action.shape == (b, br.N_CARDS)
    assert out.value.shape == (b, 3)
    assert out.margin.shape == (b,)
    choice = models.masked(out.action, torch.from_numpy(legal)).argmax(1).numpy()
    assert legal[np.arange(b), choice].all()


def test_explicit_keys_override_the_preset():
    cfg = models.resolve({"preset": "mlp_s", "width": 32})
    assert cfg == {"arch": "mlp", "width": 32, "blocks": 2}
    with pytest.raises(ValueError):
        models.resolve({"preset": "nope"})


@pytest.mark.parametrize("arch", ["deepsets", "transformer"])
def test_card_architectures_are_equivariant_to_row_order(arch):
    """Shuffling the card rows shuffles the per-card scores the same way and leaves
    the value unchanged: card identity comes from the features, not the position.
    (Suit symmetry is not built in: the suit one-hot tells suits apart, so it is
    learned from the augmentation.)"""
    torch.manual_seed(0)
    model = models.build({"preset": f"{arch}_s"}).eval()
    obs, _, _ = sample_batch()
    o = torch.from_numpy(obs)
    perm = torch.randperm(br.N_CARDS)
    cards, glob = models.split_obs(o)
    shuffled = torch.cat([cards[:, perm].reshape(len(o), -1), glob], dim=1)
    with torch.no_grad():
        base, p = model(o), model(shuffled)
    assert torch.allclose(p.action, base.action[:, perm], atol=1e-5)
    assert torch.allclose(p.value, base.value, atol=1e-5)


def test_augmenter_matches_the_rust_permutation():
    obs, legal, action = sample_batch()
    aug = SuitAugmenter(torch.device("cpu"))
    g = torch.Generator().manual_seed(3)
    k = torch.randint(len(PERMUTATIONS), (len(obs),), generator=g)  # same draw as inside
    g = torch.Generator().manual_seed(3)
    o, l, a = aug(torch.from_numpy(obs), torch.from_numpy(legal), torch.from_numpy(action), g)
    for i in range(len(obs)):
        ro, rl, ra, _ = br.permute_suits(PERMUTATIONS[k[i]], obs=obs[i : i + 1], legal=legal[i : i + 1], cards=action[i : i + 1])
        assert np.array_equal(o[i].numpy(), ro[0])
        assert np.array_equal(l[i].numpy(), rl[0])
        assert a[i].item() == ra[0]
    assert sorted(OBS_SRC[1]) == list(range(br.OBS_SIZE))  # a pure relabelling
