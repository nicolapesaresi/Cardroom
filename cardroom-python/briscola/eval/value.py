"""How well the value heads predict real results, measured on recorded games
(e.g. the evaluation matches: the network's own decisions against a reference)."""
import numpy as np
import torch

CLASSES = ("win", "draw", "loss")


@torch.no_grad()
def value_metrics(model: torch.nn.Module, device: torch.device, samples: dict, batch: int = 4096, bins: int = 10) -> dict:
    """W/D/L log-loss, Brier score, accuracy and win-probability calibration error
    (ECE over `bins` equal-width bins), margin MAE in points, and the same split
    """
    obs, outcome, margin = samples["obs"], samples["outcome"], samples["margin"]
    if len(obs) == 0:
        return {}
    probs, pred_margin = [], []
    for i in range(0, len(obs), batch):
        out = model(torch.from_numpy(obs[i : i + batch]).to(device))
        probs.append(torch.softmax(out.value.float(), dim=1).cpu().numpy())
        pred_margin.append(out.margin.float().cpu().numpy() * 120)
    p = np.concatenate(probs)
    m = np.concatenate(pred_margin)
    y = np.rint(1 - outcome).astype(int)  # 0 win, 1 draw, 2 loss
    onehot = np.eye(3)[y]
    eps = 1e-7
    out = {
        "value_logloss": float(-np.log(p[np.arange(len(y)), y] + eps).mean()),
        "value_brier": float(((p - onehot) ** 2).sum(axis=1).mean()),
        "value_acc": float((p.argmax(axis=1) == y).mean()),
        "win_ece": float(calibration_error(p[:, 0], y == 0, bins)),
        "margin_mae": float(np.abs(m - margin).mean()),
    }
    return out


def calibration_error(prob: np.ndarray, hit: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, bins - 1)
    err = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            err += sel.mean() * abs(prob[sel].mean() - hit[sel].mean())
    return err


def calibration_curve(prob: np.ndarray, hit: np.ndarray, bins: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean predicted, observed frequency, count) per bin, for reliability plots."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, bins - 1)
    pred, obs, cnt = np.full(bins, np.nan), np.full(bins, np.nan), np.zeros(bins, int)
    for b in range(bins):
        sel = idx == b
        cnt[b] = sel.sum()
        if cnt[b]:
            pred[b], obs[b] = prob[sel].mean(), hit[sel].mean()
    return pred, obs, cnt
