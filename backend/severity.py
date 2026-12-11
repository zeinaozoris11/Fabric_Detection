"""Defect severity from a binary mask.

Levels: none (no defect pixels), low (< LOW), medium (LOW <= ratio < HIGH), high (>= HIGH).
ratio = defect area / image area, or defect area / OBJECT area if an object mask is given.
Adopted limits: 1% and 2.1%. They come from the data distribution: they are the tertiles of the defect-area
ratios of the real defective test images (`suggest_thresholds`), so each level holds about one third of the
defects. The first guess (2% / 8%) was not based on the data. Re-derive them on validation data before any
deployment and check them with a domain expert (`threshold_table` compares candidates).
"""
import cv2
import numpy as np

DEFAULT_LOW = 0.01
DEFAULT_HIGH = 0.021
LEVELS = ("none", "low", "medium", "high")


def severity_level(ratio, low=DEFAULT_LOW, high=DEFAULT_HIGH):
    if ratio <= 0:
        return "none"
    if ratio < low:
        return "low"
    if ratio < high:
        return "medium"
    return "high"


def estimate_object_mask(image_rgb):
    """Rough foreground (the fabric/object) mask: Otsu threshold + biggest blob, holes filled.
    Use it only when the object does not fill the whole image."""
    gray = cv2.cvtColor(np.asarray(image_rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if binary.mean() < 127:          # the object is the bigger side
        binary = 255 - binary
    count, labels, stats, _ = cv2.connectedComponentsWithStats((binary > 0).astype(np.uint8))
    if count <= 1:
        return np.ones(gray.shape, dtype=bool)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    contours, _ = cv2.findContours((labels == biggest).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)


def compute_severity(mask, object_mask=None, low=DEFAULT_LOW, high=DEFAULT_HIGH):
    """mask: binary defect mask (H,W). object_mask: optional binary object mask (H,W).
    Returns dict: ratio, level, area_px, n_regions, largest_region_ratio."""
    defect = np.asarray(mask) > 0
    if object_mask is not None:
        obj = np.asarray(object_mask) > 0
        defect = defect & obj
        denominator = int(obj.sum())
    else:
        denominator = defect.size
    denominator = max(denominator, 1)
    area = int(defect.sum())
    count, _, stats, _ = cv2.connectedComponentsWithStats(defect.astype(np.uint8))
    largest = int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0
    ratio = area / denominator
    return {
        "ratio": float(ratio),
        "level": severity_level(ratio, low, high),
        "area_px": area,
        "n_regions": int(count - 1),
        "largest_region_ratio": float(largest / denominator),
    }


def suggest_thresholds(ratios, quantiles=(1 / 3, 2 / 3)):
    """Data-driven starting point: tertiles of the real defect-area ratios (ratios > 0 only)."""
    ratios = np.asarray([r for r in ratios if r > 0], dtype=float)
    if len(ratios) == 0:
        return DEFAULT_LOW, DEFAULT_HIGH
    low, high = np.quantile(ratios, quantiles)
    return float(low), float(high)


def threshold_table(ratios, candidates):
    """Share of defects in each level for several (low, high) pairs. candidates = {name: (low, high)}."""
    ratios = [r for r in ratios if r > 0]
    rows = []
    for name, (low, high) in candidates.items():
        levels = [severity_level(r, low, high) for r in ratios]
        row = {"thresholds": name, "low": low, "high": high, "n_defects": len(ratios)}
        for level in ("low", "medium", "high"):
            row[f"share_{level}"] = float(np.mean([x == level for x in levels])) if levels else float("nan")
        rows.append(row)
    return rows
