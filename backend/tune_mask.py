"""Finds better mask settings for every trained fabric, using the real ground-truth masks.
Half of the defective images choose the settings, the other half measures them.

Run once inside StitchingNet-Seg:   python tune_mask.py
(For the website only. Do not report these numbers as the paper's test results.)
"""
import itertools
import json
import zlib

import numpy as np

import a2_predict
import config
from io_utils import read_mask_binary, read_rgb
from mask_utils import refine
from preprocessing import resize_mask

OUT = config.PROJECT_DIR / "outputs" / "mask_calib.json"
GRID = list(itertools.product((0.6, 0.8, 1.0, 1.25, 1.5, 2.0), (0.0, 0.4, 0.5, 0.6, 0.7), (0, 30, 100)))


def iou(a, b):
    a, b = a > 0, b > 0
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def run(per_folder=20):
    result = {}
    for name, letter in config.FABRICS.items():
        if not (config.PROJECT_DIR / "outputs" / "weights" / name / "patchcore.pt").is_file():
            continue
        halves = ([], [])
        for folder in sorted(config.PROJECT_DIR.glob(f"dataset/{letter}. */*")):
            if folder.name.startswith("0."):
                continue
            files = sorted((folder / "image").glob("*"), key=lambda p: zlib.crc32(p.name.encode()))
            for i, f in enumerate(files[:per_folder]):
                gt = folder / "mask" / (f.stem + ".png")
                if not gt.is_file():
                    continue
                r = a2_predict.predict(read_rgb(f), name, "full")
                amap = r["anomaly_map"]
                halves[i % 2].append((amap, resize_mask(read_mask_binary(gt), amap.shape[0])))
        tune, check = halves
        if not tune or not check:
            print("not enough masks for", name)
            continue

        def score(settings, data):
            return float(np.mean([iou(refine(a, *settings), g) for a, g in data]))

        best = max(GRID, key=lambda s: score(s, tune))
        before, after = score((1.0, 0.0, 0), check), score(best, check)
        if after <= before:                       # no real gain: keep the original mask
            best = (1.0, 0.0, 0)
        result[name] = {"k": best[0], "beta": best[1], "min_area": best[2]}
        print(f"{name}: mean IoU before {before:.3f} -> after {max(after, before):.3f}   settings {result[name]}")
    if not result:
        raise SystemExit("nothing tuned - run this inside StitchingNet-Seg")
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    run()
