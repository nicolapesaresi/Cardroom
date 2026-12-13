"""ONNX export: the contract read by the Rust inference (`briscola::nn::onnx`).

    uv run python -m briscola.export runs/<name>/checkpoints/best.pt [out.onnx]

Input `obs` [B, OBS_SIZE] f32 (dynamic B); outputs `action` [B, 40], `value` [B, 3]
(W/D/L logits), `margin` [B]. Legacy (TorchScript) exporter, opset 17.
"""
import argparse
import warnings
from pathlib import Path

import torch

from cardroom import briscola as br

from . import models


class _Plain(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, obs: torch.Tensor):
        h = self.model(obs)
        return h.action, h.value, h.margin


def export(model: torch.nn.Module, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    model = model.cpu().eval() if next(model.parameters()).device.type != "cpu" else model.eval()
    dummy = torch.zeros(2, br.OBS_SIZE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        # attention fast-path checks are traced as constants; outputs are verified against
        # torch at several batch sizes in tests/test_net.py
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        torch.onnx.export(
            _Plain(model), (dummy,), str(path), input_names=["obs"], output_names=["action", "value", "margin"],
            dynamic_axes={"obs": {0: "B"}, "action": {0: "B"}, "value": {0: "B"}, "margin": {0: "B"}},
            opset_version=17, dynamo=False,
        )
    model.train(was_training)
    return path


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> torch.nn.Module:
    ck = torch.load(path, map_location=device)
    model = models.build(ck["model_cfg"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path, nargs="?")
    args = ap.parse_args(argv)
    out = args.out or args.checkpoint.with_suffix(".onnx")
    export(load_checkpoint(args.checkpoint), out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
