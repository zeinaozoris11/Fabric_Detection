from pathlib import Path

import numpy as np
import torch

import a2_config as cfg
from a2_metrics import image_scores, sigmoid
from a2_models import (DEVICE, TYPE_NAMES, ConvAutoencoder, PatchCore, ResNet18Baseline,
                       ae_maps, denorm, gradcam, load_ae)
from io_utils import read_rgb
from ip_utils import load_json
from preprocessing import preprocess


class DefectInspector:
    """Loads the saved weights of one fabric + one setting (full / defects_20 / defects_5)."""

    def __init__(self, category, setting="full", primary=None, device=DEVICE):
        self.category, self.setting, self.device = category, setting, device
        self.primary = primary or cfg.PRIMARY
        if self.primary not in ("patchcore", "ae", "ensemble"):
            raise ValueError("primary must be 'patchcore', 'ae' or 'ensemble'")
        folder = cfg.WEIGHTS_DIR / category
        self.ae = load_ae(folder / "ae.pt", device)
        self.pc = PatchCore.load(folder / "patchcore.pt", device)
        ckpt = torch.load(folder / f"baseline_{setting}.pt", map_location="cpu")
        self.baseline = ResNet18Baseline(pretrained=False)
        self.baseline.load_state_dict(ckpt["state"])
        self.baseline.to(device).eval()
        self.calib = load_json(folder / "calib.json")
        self.base_calib = load_json(folder / f"baseline_{setting}.json")

    # ---- core: works on a batch of already-preprocessed tensors (B,3,224,224)
    @torch.no_grad()
    def predict_tensor(self, x, with_maps=True):
        x = x.to(self.device)
        ae_map, recon = ae_maps(self.ae, x)
        pc_map = self.pc.maps(x)
        logit, type_logits = self.baseline(x)
        base_prob = torch.sigmoid(logit).cpu().numpy()
        type_prob = torch.softmax(type_logits, dim=1).cpu().numpy()

        c_ae, c_pc = self.calib["ae"], self.calib["pc"]
        s_ae = image_scores(ae_map, cfg.AE_SCORE_FRAC)
        s_pc = image_scores(pc_map, 0.0)
        p_ae = sigmoid((s_ae - c_ae["img_thr"]) / c_ae["img_scale"])
        p_pc = sigmoid((s_pc - c_pc["img_thr"]) / c_pc["img_scale"])
        n_ae = ae_map / max(c_ae["pix_thr"], 1e-8)   # normalized maps: 1.0 = pixel threshold
        n_pc = pc_map / max(c_pc["pix_thr"], 1e-8)
        if self.primary == "patchcore":
            p_main, norm_map = p_pc, n_pc
        elif self.primary == "ae":
            p_main, norm_map = p_ae, n_ae
        else:
            p_main, norm_map = (p_ae + p_pc) / 2.0, (n_ae + n_pc) / 2.0

        recon_img = denorm(recon)
        results = []
        for i in range(len(x)):
            is_defect = bool(p_main[i] >= 0.5)
            confidence = float(max(p_main[i], 1.0 - p_main[i]))
            baseline_defect = bool(base_prob[i] >= self.base_calib["thr"])
            type_index = int(type_prob[i].argmax())
            type_conf = float(type_prob[i][type_index])
            reasons = []
            if confidence < cfg.REVIEW_CONFIDENCE:
                reasons.append("low_confidence")
            if baseline_defect != is_defect:
                reasons.append("models_disagree")
            if is_defect and type_conf < cfg.TYPE_REVIEW_CONFIDENCE:
                reasons.append("low_type_confidence")
            result = {
                "is_defect": is_defect,
                "defect_type": TYPE_NAMES[type_index] if is_defect else "normal",
                "confidence": confidence,
                "type_confidence": type_conf,
                "needs_human_review": bool(reasons),
                "review_reasons": reasons,
                "p_defect": float(p_main[i]),
                "ae_score": float(s_ae[i]), "pc_score": float(s_pc[i]),
                "p_ae": float(p_ae[i]), "p_pc": float(p_pc[i]),
                "baseline_prob": float(base_prob[i]), "baseline_defect": baseline_defect,
                "type_pred_raw": TYPE_NAMES[type_index],
            }
            if with_maps:
                mask = ((norm_map[i] > 1.0) & is_defect).astype(np.uint8) * 255
                result.update({
                    "reconstruction": recon_img[i],
                    "anomaly_map": norm_map[i].astype(np.float32),
                    "mask": mask,
                    "maps": {"ae": ae_map[i], "pc": pc_map[i]},
                })
            results.append(result)
        return results

    # ---- single image (path or RGB uint8 array)
    def _to_tensor(self, image):
        if isinstance(image, (str, Path)):
            image = read_rgb(image)
        return torch.from_numpy(preprocess(np.asarray(image), cfg.PRESET))[None]

    def predict(self, image, with_maps=True):
        x = self._to_tensor(image)
        result = self.predict_tensor(x, with_maps)[0]
        result["category"], result["setting"], result["primary"] = self.category, self.setting, self.primary
        if with_maps:
            result["input"] = denorm(x)[0]
        return result

    def gradcam(self, image):
        """Grad-CAM heatmap (H,W) in [0,1] of the Baseline for one image."""
        return gradcam(self.baseline, self._to_tensor(image).to(self.device))[0]


_CACHE = {}


def predict(image, category, setting="full", primary=None, with_maps=True):
    """Main entry point: image path or RGB array -> dict with decision, type, confidence, maps, mask."""
    key = (category, setting, primary or cfg.PRIMARY)
    if key not in _CACHE:
        _CACHE[key] = DefectInspector(category, setting, primary)
    return _CACHE[key].predict(image, with_maps)


def show_prediction(result, gt_mask=None):
    import matplotlib.pyplot as plt
    panels = [("input", result["input"], None), ("reconstruction", result["reconstruction"], None),
              ("anomaly map (1.0 = threshold)", result["anomaly_map"], "jet"),
              ("predicted mask", result["mask"], "gray")]
    if gt_mask is not None:
        panels.append(("ground-truth mask", gt_mask, "gray"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6))
    for ax, (title, image, cmap) in zip(axes, panels):
        ax.imshow(image, cmap=cmap, **({"vmin": 0, "vmax": max(2.0, float(image.max()))} if cmap == "jet" else {}))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    verdict = result["defect_type"] if result["is_defect"] else "normal"
    review = "HUMAN REVIEW: " + ", ".join(result["review_reasons"]) if result["needs_human_review"] else "auto-accepted"
    fig.suptitle(f"{verdict} | confidence {result['confidence']:.2f} | type conf {result['type_confidence']:.2f} | {review}",
                 fontsize=10)
    fig.tight_layout()
    return fig
