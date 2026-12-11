import hashlib
import json
import random
import zlib
from pathlib import Path

import numpy as np


def stable_rng(*parts):
    entropy = [zlib.crc32(str(part).encode("utf-8")) for part in parts]
    return np.random.default_rng(entropy)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        json.dump(obj, file, indent=2, ensure_ascii=False, sort_keys=True)
        file.write("\n")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mask_rel_path(rel):
    category, _, _, name = rel.split("/")
    return f"{category}/ground_truth/defect/{name}"


def evenly_spaced(items, count):
    if len(items) <= count:
        return list(items)
    positions = np.linspace(0, len(items) - 1, count).round().astype(int)
    return [items[i] for i in positions]


def _walk(folder, depth, max_depth, max_files):
    if depth > max_depth:
        return
    indent = "    " * depth
    entries = sorted(folder.iterdir())
    for sub in (p for p in entries if p.is_dir()):
        total = sum(1 for p in sub.rglob("*") if p.is_file())
        print(f"{indent}{sub.name}/  ({total} files)")
        _walk(sub, depth + 1, max_depth, max_files)
    files = [p for p in entries if p.is_file()]
    for file in files[:max_files]:
        print(f"{indent}{file.name}")
    if len(files) > max_files:
        print(f"{indent}... (+{len(files) - max_files} more)")


def show_tree(root, max_depth=3, max_files=2):
    root = Path(root)
    print(f"{root.name}/")
    _walk(root, 1, max_depth, max_files)
