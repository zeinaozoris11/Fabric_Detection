"""Turns the anomaly map (1.0 = project threshold) into the final mask."""
import cv2
import numpy as np


def refine(amap, k=1.0, beta=0.0, min_area=0):
    """keep pixels above max(k, beta * strongest pixel), then drop regions smaller than min_area."""
    mask = (amap > max(k, beta * float(amap.max()))).astype(np.uint8)
    if min_area:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        keep = stats[:, cv2.CC_STAT_AREA] >= min_area
        keep[0] = False
        mask = keep[labels].astype(np.uint8)
    return mask * 255
