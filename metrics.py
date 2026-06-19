# metrics.py
import numpy as np
import torch

EPS = 1e-7
THRESHOLD = 0.5  # pred 阈值


def _to_tensor(x) -> torch.Tensor:
    if torch.is_tensor(x):
        return x
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x)
    raise TypeError(f"Unsupported type: {type(x)}")


def _normalize_gt(t: torch.Tensor) -> torch.Tensor:
    # 兼容 0/255 mask
    if t.max() > 1.0:
        t = t / 255.0
    return t


def _prob_from_output(output, from_logits=True) -> torch.Tensor:
    o = _to_tensor(output).float()
    return torch.sigmoid(o) if from_logits else o


def _bin_target(target, thr=0.5, like: torch.Tensor = None) -> torch.Tensor:
    t = _normalize_gt(_to_tensor(target).float())
    if like is not None and t.device != like.device:
        t = t.to(like.device)
    return (t >= thr)


def _bin_pred(output, thr=THRESHOLD, from_logits=True) -> torch.Tensor:
    p = _prob_from_output(output, from_logits=from_logits)
    return (p >= thr)


def iou_score(output, target, thr=THRESHOLD, from_logits=True) -> float:
    o = _to_tensor(output)
    p = _bin_pred(o, thr=thr, from_logits=from_logits).bool()
    t = _bin_target(target, thr=0.5, like=o).bool()

    inter = (p & t).sum(dim=(1, 2, 3)).float()
    union = (p | t).sum(dim=(1, 2, 3)).float()
    iou = (inter + EPS) / (union + EPS)
    return float(iou.mean().item())


def dice_coef(output, target, thr=THRESHOLD, from_logits=True, hard=True) -> float:
    o = _to_tensor(output)
    t = _bin_target(target, thr=0.5, like=o).float()

    if hard:
        p = _bin_pred(o, thr=thr, from_logits=from_logits).float()
    else:
        p = _prob_from_output(o, from_logits=from_logits)

    inter = (p * t).sum(dim=(1, 2, 3))
    denom = p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3))
    dice = (2 * inter + EPS) / (denom + EPS)
    return float(dice.mean().item())


def get_accuracy(output, target, thr=THRESHOLD, from_logits=True) -> float:
    o = _to_tensor(output)
    p = _bin_pred(o, thr=thr, from_logits=from_logits)
    t = _bin_target(target, thr=0.5, like=o)
    acc = (p == t).float().mean(dim=(1, 2, 3))
    return float(acc.mean().item())


def get_specificity(output, target, thr=THRESHOLD, from_logits=True) -> float:
    o = _to_tensor(output)
    p = _bin_pred(o, thr=thr, from_logits=from_logits)
    t = _bin_target(target, thr=0.5, like=o)

    tn = ((~p) & (~t)).sum(dim=(1, 2, 3)).float()
    neg = (~t).sum(dim=(1, 2, 3)).float()
    sp = tn / (neg + EPS)
    return float(sp.mean().item())


def get_precision(output, target, thr=THRESHOLD, from_logits=True) -> float:
    o = _to_tensor(output)
    p = _bin_pred(o, thr=thr, from_logits=from_logits)
    t = _bin_target(target, thr=0.5, like=o)

    tp = (p & t).sum(dim=(1, 2, 3)).float()
    pp = p.sum(dim=(1, 2, 3)).float()
    prec = tp / (pp + EPS)
    return float(prec.mean().item())


def get_recall(output, target, thr=THRESHOLD, from_logits=True) -> float:
    o = _to_tensor(output)
    p = _bin_pred(o, thr=thr, from_logits=from_logits)
    t = _bin_target(target, thr=0.5, like=o)

    tp = (p & t).sum(dim=(1, 2, 3)).float()
    pos = t.sum(dim=(1, 2, 3)).float()
    rec = tp / (pos + EPS)
    return float(rec.mean().item())


def get_F1(output, target, thr=THRESHOLD, from_logits=True) -> float:
    prec = get_precision(output, target, thr=thr, from_logits=from_logits)
    rec = get_recall(output, target, thr=thr, from_logits=from_logits)
    return float((2 * prec * rec) / (prec + rec + EPS))
