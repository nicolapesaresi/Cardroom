"""Architectures selected by config: `build(cfg)` with `cfg = {"preset": ...}` and/or
`{"arch": ..., **kwargs}` (explicit keys override the preset)."""
from torch import nn

from .common import Heads, masked, split_obs
from .deepsets import DeepSets
from .mlp import ResMLP
from .transformer import CardTransformer

ARCHS: dict[str, type[nn.Module]] = {"mlp": ResMLP, "deepsets": DeepSets, "transformer": CardTransformer}

# Two sizes per family for the architecture screen.
PRESETS: dict[str, dict] = {
    "mlp_s": {"arch": "mlp", "width": 256, "blocks": 2},
    "mlp_l": {"arch": "mlp", "width": 1024, "blocks": 4},
    "deepsets_s": {"arch": "deepsets", "width": 128, "phi_blocks": 2, "rho_blocks": 2},
    "deepsets_l": {"arch": "deepsets", "width": 256, "phi_blocks": 3, "rho_blocks": 3},
    "transformer_s": {"arch": "transformer", "width": 64, "layers": 2, "heads": 4},
    "transformer_l": {"arch": "transformer", "width": 128, "layers": 4, "heads": 8},
}


def resolve(cfg: dict) -> dict:
    """Preset merged with explicit keys; the result fully describes the model."""
    cfg = dict(cfg)
    preset = cfg.pop("preset", None)
    if preset is not None:
        if preset not in PRESETS:
            raise ValueError(f"unknown model preset {preset!r}; known: {', '.join(PRESETS)}")
        cfg = {**PRESETS[preset], **cfg}
    if cfg.get("arch") not in ARCHS:
        raise ValueError(f"unknown model arch {cfg.get('arch')!r}; known: {', '.join(ARCHS)}")
    return cfg


def build(cfg: dict) -> nn.Module:
    cfg = resolve(cfg)
    kwargs = {k: v for k, v in cfg.items() if k != "arch"}
    return ARCHS[cfg["arch"]](**kwargs)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


__all__ = ["ARCHS", "PRESETS", "Heads", "build", "masked", "n_params", "resolve", "split_obs"]
