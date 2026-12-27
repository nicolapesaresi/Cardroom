"""TOML run configs with dotted command-line overrides (`--set model.preset=mlp_l`)."""
import copy
import tomllib
from pathlib import Path
from typing import Any


def load(path: str | Path, overrides: list[str] = ()) -> dict[str, Any]:
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    for item in overrides:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"override must be key=value: {item!r}")
        set_dotted(cfg, key.strip(), parse_value(raw.strip()))
    return cfg


def parse_value(raw: str) -> Any:
    """TOML literal if it parses (numbers, booleans, arrays, quoted strings), else a bare string."""
    try:
        return tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError:
        return raw


def set_dotted(cfg: dict, key: str, value: Any) -> None:
    *parents, leaf = key.split(".")
    node = cfg
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = value


def dumps(cfg: dict, prefix: str = "") -> str:
    """Minimal TOML writer for the flat-tables-of-scalars/arrays configs used here."""
    scalars = {k: v for k, v in cfg.items() if not isinstance(v, dict)}
    tables = {k: v for k, v in cfg.items() if isinstance(v, dict)}
    lines = []
    if prefix and scalars:
        lines.append(f"[{prefix}]")
    for k, v in scalars.items():
        lines.append(f"{k} = {_literal(v)}")
    for k, v in tables.items():
        if lines:
            lines.append("")
        lines.append(dumps(v, f"{prefix}.{k}" if prefix else k))
    return "\n".join(lines)


def _literal(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_literal(x) for x in v) + "]"
    raise TypeError(f"cannot write {type(v).__name__} to TOML")


def merged(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merged(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out
