"""Simple fabric recogniser (used only when your own fabric_id.py is not there).
Compares a photo with GOOD images of each fabric using ImageNet ResNet18 features.

Build it once, inside StitchingNet-Seg:   python fabric_id_simple.py
"""
from pathlib import Path

import numpy as np
import torch
import torchvision

import config
from io_utils import read_rgb
from preprocessing import preprocess

BANK = config.PROJECT_DIR / "outputs" / "fabric_bank.npz"
_net = None


def _embed(rgb):
    global _net
    if _net is None:
        _net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        _net.fc = torch.nn.Identity()
        _net.eval()
    with torch.no_grad():
        v = _net(torch.from_numpy(preprocess(rgb, "basic"))[None])[0].numpy()
    return v / (np.linalg.norm(v) + 1e-8)


def _vote(v, vectors, names, k=5):
    near = np.argsort(vectors @ v)[::-1][:k]
    found, count = np.unique(names[near], return_counts=True)
    best = int(count.argmax())
    return str(found[best]), float(count[best] / len(near))


def identify(rgb):
    data = np.load(BANK)
    return _vote(_embed(rgb), data["vectors"], data["names"])


def build(per_fabric=60, test_per_fabric=10):
    vectors, names, held = [], [], []
    for name, letter in config.FABRICS.items():
        files = sorted(config.PROJECT_DIR.glob(f"dataset/{letter}. */0. Normal/image/*"))
        if not files:
            print("no good images for", name)
            continue
        rng = np.random.default_rng(config.SEED)
        files = [files[i] for i in rng.permutation(len(files))]
        held += [(_embed(read_rgb(f)), name) for f in files[:test_per_fabric]]
        for f in files[test_per_fabric:test_per_fabric + per_fabric]:
            vectors.append(_embed(read_rgb(f)))
            names.append(name)
        print("done", name)
    if not vectors:
        raise SystemExit("no images found - run this inside StitchingNet-Seg")
    vectors, names = np.stack(vectors), np.array(names)
    BANK.parent.mkdir(parents=True, exist_ok=True)
    np.savez(BANK, vectors=vectors, names=names)
    right = sum(_vote(v, vectors, names)[0] == n for v, n in held)
    print(f"saved {BANK}\naccuracy on {len(held)} images not in the bank: {right / len(held):.1%}")


if __name__ == "__main__":
    build()
