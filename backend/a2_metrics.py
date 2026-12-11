import numpy as np
from sklearn.metrics import f1_score


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def image_scores(maps, frac=0.0):
    """Image-level anomaly score = mean of the top `frac` pixels of each map (frac=0 -> max)."""
    flat = np.asarray(maps, dtype=np.float32).reshape(len(maps), -1)
    k = max(1, int(flat.shape[1] * frac))
    return np.partition(flat, -k, axis=1)[:, -k:].mean(axis=1)


def best_f1_threshold(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    values = np.unique(scores)
    if len(values) == 1:
        return float(values[0])
    best_f1, best_thr = -1.0, float(values[0])
    for thr in (values[:-1] + values[1:]) / 2.0:
        f1 = f1_score(labels, scores >= thr, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    return best_thr


def dice_iou(pred, gt):
    pred = np.asarray(pred).astype(bool)
    gt = np.asarray(gt).astype(bool)
    inter = float((pred & gt).sum())
    total = float(pred.sum() + gt.sum())
    union = float((pred | gt).sum())
    dice = 2.0 * inter / total if total else 1.0
    iou = inter / union if union else 1.0
    return dice, iou


def best_pixel_threshold(maps, masks, labels,
                         quantiles=(0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999)):
    """Pixel threshold (on the anomaly map) that gives the best mean Dice on the defective val images."""
    maps = np.asarray(maps)
    masks = np.asarray(masks) > 0
    labels = np.asarray(labels)
    candidates = np.unique(np.quantile(maps[:, ::4, ::4].ravel(), quantiles))
    defect_ids = np.flatnonzero(labels == 1)
    if len(defect_ids) == 0:
        return float(candidates[-1])
    best_dice, best_thr = -1.0, float(candidates[-1])
    for thr in candidates:
        dice = float(np.mean([dice_iou(maps[i] > thr, masks[i])[0] for i in defect_ids]))
        if dice > best_dice:
            best_dice, best_thr = dice, float(thr)
    return best_thr
