"""ReBeL: Rust inference = PyTorch, augmentation, and a smoke run of the trainer."""
import numpy as np
import torch

from cardroom import briscola as br
from briscola import config, runs
from briscola.models.pbs import CUT_HANDS, PUBLIC_SIZE, PbsValueNet, SuitAugmenter, export_pbs, suit_permutations
from briscola.train.rebel import DEFAULT_CONFIG, RebelTrainer


def test_contract_matches_rust():
    assert (br.PBS_PUBLIC_SIZE, br.PBS_CUT_HANDS) == (PUBLIC_SIZE, CUT_HANDS)


def test_rust_inference_matches_torch(tmp_path):
    torch.manual_seed(0)
    net = PbsValueNet(width=32).eval()
    path = export_pbs(net, tmp_path / "v.onnx")
    for h in (1, 37, CUT_HANDS):
        hands = torch.randperm(CUT_HANDS)[:h].sort().values
        public, ranges = torch.rand(5, PUBLIC_SIZE), torch.rand(5, 2 * h)
        with torch.inference_mode():
            want = net(public, ranges, hands).numpy()
        got = br.pbs_values(str(path), public.numpy(), ranges.numpy(), hands.numpy())
        np.testing.assert_allclose(got, want, atol=1e-5)


def test_suit_permutations_relabel_hands_consistently():
    hands, cards = suit_permutations()
    assert sorted(hands[3]) == list(range(CUT_HANDS)) and sorted(cards[5]) == list(range(40))
    assert (cards[:, :10] == np.arange(10)).all()  # trump stays
    # a real example keeps its mass and its mask under relabelling
    e = br.rebel_exact_cuts(2, seed=1)
    aug = SuitAugmenter(torch.device("cpu"))
    b = {k: torch.from_numpy(e[k]) for k in ("public", "ranges", "targets", "mask")}
    p, r, t, m = aug(torch.Generator().manual_seed(0), b["public"], b["ranges"], b["targets"], b["mask"])
    assert torch.allclose(r.sum(-1), b["ranges"].sum(-1)) and m.sum() == b["mask"].sum()
    assert p[:, :40].sum() == b["public"][:, :40].sum() and torch.equal(p[:, 80:], b["public"][:, 80:])


OVERRIDES = [
    "run.device='cpu'", "model.width=16", "selfplay.games=2", "selfplay.iterations=3",
    "train.max_generations=2", "train.batch=16", "train.reuse=1",
    "eval.every=1", "eval.rounds=1", "eval.iterations=2", "eval.opponents=['random']", "eval.names=['random']",
    "eval.select=random", "eval.exact_cuts=4",
]


def test_rebel_smoke_run_logs_every_generation(tmp_path):
    cfg = config.load(DEFAULT_CONFIG, OVERRIDES)
    run = runs.Run("rebel", tmp_path)
    run.save_config(cfg)
    RebelTrainer(cfg, run).train()
    m = runs.read_metrics(run.dir)
    kinds = {k: [r for r in m if r["kind"] == k] for k in ("selfplay", "heldout", "train", "exact", "eval")}
    assert [r["generation"] for r in kinds["selfplay"]] == [0, 1]
    assert len(kinds["heldout"]) == 2 and len(kinds["train"]) == 2 and len(kinds["exact"]) == 2
    assert [r["generation"] for r in kinds["eval"]] == [1]
    assert kinds["selfplay"][0]["examples"] == 38
    for key in ("result_rmse", "margin_rmse_points", "result_rmse/tricks_16_19", "target_result_std"):
        assert key in kinds["heldout"][-1]
    assert "exact_result_rmse" in kinds["exact"][-1]
    assert "score/random" in kinds["eval"][-1]
    assert run.checkpoint("best").exists() and (run.dir / "onnx" / "gen_0001.onnx").exists()
    meta = runs.read_meta(run.dir)
    assert meta["summary"]["generations"] == 2
    again = RebelTrainer(cfg, runs.Run("rebel", tmp_path, resume=True), resume=True)
    assert again.generation == 2
