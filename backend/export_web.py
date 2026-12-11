"""Makes the GitHub Pages version in docs/. Run once inside StitchingNet-Seg:
    pip install onnx
    python backend/export_web.py
"""
import json
import shutil

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

import a2_config as cfg
import config
from a2_models import TYPE_NAMES, PatchCore, ResNet18Baseline

ROOT = config.PROJECT_DIR
DOCS = ROOT / "docs"
MODELS = DOCS / "models"
PART = 24 * 1024 * 1024      # GitHub's browser upload accepts files up to 25 MB


class Fabric(torch.nn.Module):
    """PatchCore distance map (blurred like the Python code) + the baseline's two heads."""

    def __init__(self, pc, base):
        super().__init__()
        self.pc, self.base = pc, base
        self.register_buffer("bank", pc.bank)
        k = torch.exp(-(torch.arange(33.0) - 16) ** 2 / (2 * cfg.MAP_SIGMA ** 2))
        self.register_buffer("k", (k / k.sum()).view(1, 1, 1, 33))

    def forward(self, x):
        p = self.pc
        f2 = p.layer2(p.layer1(p.stem(x)))
        f3 = p.layer3(f2)
        f2, f3 = F.avg_pool2d(f2, 3, 1, 1), F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=(28, 28), mode="bilinear", align_corners=False)
        q = torch.cat([f2, f3], 1).permute(0, 2, 3, 1).reshape(784, 384)
        d2 = (q * q).sum(1, keepdim=True) + (self.bank * self.bank).sum(1) - 2 * q @ self.bank.t()
        m = d2.min(1).values.clamp(min=0).sqrt().view(1, 1, 28, 28)
        m = F.interpolate(m, size=(224, 224), mode="bilinear", align_corners=False)
        m = F.conv2d(F.pad(m, (16, 16, 16, 16), mode="reflect"), self.k)
        m = F.conv2d(m, self.k.transpose(2, 3))
        logit, types = self.base(x)
        return m.view(224, 224), logit, types


def export(module, name, outputs):
    path = MODELS / f"{name}.onnx"
    args = (module.eval(), torch.zeros(1, 3, 224, 224), str(path))
    kw = dict(input_names=["x"], output_names=outputs, opset_version=17)
    try:
        torch.onnx.export(*args, dynamo=False, **kw)
    except TypeError:                        # older torch has no "dynamo" argument
        torch.onnx.export(*args, **kw)
    data = path.read_bytes()
    path.unlink()
    files = []
    for i in range(0, len(data), PART):
        files.append(f"{name}.part{i // PART}")
        (MODELS / files[-1]).write_bytes(data[i:i + PART])
    print(f"  {name}: {len(data) / 1e6:.0f} MB in {len(files)} file(s)")
    return files


def main():
    shutil.rmtree(DOCS, ignore_errors=True)
    MODELS.mkdir(parents=True)
    meta = {"types": TYPE_NAMES, "review": cfg.REVIEW_CONFIDENCE, "type_review": cfg.TYPE_REVIEW_CONFIDENCE,
            "fabrics": {}, "files": {}}
    tune = ROOT / "outputs" / "mask_calib.json"
    tune = json.loads(tune.read_text()) if tune.is_file() else {}
    for name in config.FABRICS:
        folder = cfg.WEIGHTS_DIR / name
        if not (folder / "patchcore.pt").is_file():
            continue
        pc = PatchCore.load(folder / "patchcore.pt", "cpu")
        base = ResNet18Baseline(pretrained=False)
        base.load_state_dict(torch.load(folder / "baseline_full.pt", map_location="cpu")["state"])
        calib = json.loads((folder / "calib.json").read_text())["pc"]
        thr = json.loads((folder / "baseline_full.json").read_text())["thr"]
        meta["files"][name] = export(Fabric(pc, base), name, ["map", "logit", "types"])
        meta["fabrics"][name] = {**calib, "base_thr": thr, "tune": tune.get(name)}
    if not meta["fabrics"]:
        raise SystemExit("no weights found in outputs/weights - run this inside StitchingNet-Seg")
    bank = ROOT / "outputs" / "fabric_bank.npz"
    if bank.is_file():                       # made by fabric_id_simple.py
        data = np.load(bank)
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = torch.nn.Identity()
        meta["files"]["embed"] = export(net, "embed", ["v"])
        meta["bank"] = {"vectors": np.round(data["vectors"], 5).tolist(), "names": data["names"].tolist()}
    (MODELS / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    page = page.replace("<script>", '<style>#filterrow,#usedetrow,#pdfs{display:none!important}</style>\n'
                        '<script src="web.js"></script>\n<script>', 1)
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    shutil.copy(ROOT / "static" / "web.js", DOCS / "web.js")
    (DOCS / ".nojekyll").write_text("")
    print("done ->", DOCS)


if __name__ == "__main__":
    main()
