"""ReBeL value network: leaving out impossible hands must not change the other values."""
import torch

from briscola.models.pbs import CUT_HANDS, PUBLIC_SIZE, PbsValueNet


def test_values_do_not_depend_on_impossible_hands():
    torch.manual_seed(0)
    net = PbsValueNet(width=32).eval()
    hands = torch.randperm(CUT_HANDS)[:50].sort().values
    public, some = torch.rand(3, PUBLIC_SIZE), torch.rand(3, 2, 50)
    full = torch.zeros(3, 2, CUT_HANDS)
    full[:, :, hands] = some
    with torch.inference_mode():
        a = net(public, some.flatten(1), hands).view(3, 4, 50)
        b = net(public, full.flatten(1), torch.arange(CUT_HANDS)).view(3, 4, CUT_HANDS)[:, :, hands]
    assert torch.allclose(a, b, atol=1e-5)
