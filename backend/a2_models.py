import copy

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

import a2_config as cfg
import config

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# the 7 real defect classes of the dataset -> index 0..6 of the "type head"
TYPE_IDS = sorted(config.REAL_DEFECT_CLASSES)
TYPE_NAMES = [config.REAL_DEFECT_CLASSES[i] for i in TYPE_IDS]
_ID_TO_INDEX = {defect_id: index for index, defect_id in enumerate(TYPE_IDS)}

_MEAN = torch.tensor(config.IMAGENET_MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(config.IMAGENET_STD).view(1, 3, 1, 1)


def type_index(defect_id):
    return _ID_TO_INDEX.get(int(defect_id), -100)  # -100 = ignored by the loss


def denorm(x):
    """(B,3,H,W) normalized tensor -> (B,H,W,3) uint8 numpy."""
    x = x.detach().cpu() * _STD + _MEAN
    return (x.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy()


def _resnet18(pretrained):
    if pretrained:
        try:
            return torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        except Exception as error:  # no internet / blocked download
            print("warning: could not load ImageNet weights, using random init:", error)
    return torchvision.models.resnet18(weights=None)


def _blur(maps, sigma=cfg.MAP_SIGMA):
    out = np.empty_like(maps, dtype=np.float32)
    for i, one in enumerate(maps):
        out[i] = cv2.GaussianBlur(one.astype(np.float32), (0, 0), sigma)
    return out


# --------------------------------------------------------------------------- Baseline
class ResNet18Baseline(nn.Module):
    """ResNet18 with two heads: good/defect (1 logit) and defect type (7 logits)."""

    def __init__(self, pretrained=True, n_types=len(TYPE_IDS)):
        super().__init__()
        net = _resnet18(pretrained)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.2)
        self.fc_bin = nn.Linear(512, 1)
        self.fc_type = nn.Linear(512, n_types)

    def forward(self, x):
        x = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        features = self.dropout(self.pool(x).flatten(1))
        return self.fc_bin(features).squeeze(1), self.fc_type(features)


def gradcam(model, x):
    """Grad-CAM of the 'defect' logit on the last conv block. x: (B,3,H,W) -> (B,H,W) in [0,1]."""
    model.eval()
    store = {}

    def forward_hook(module, inputs, output):
        store["act"] = output
        output.register_hook(lambda grad: store.__setitem__("grad", grad))

    handle = model.layer4.register_forward_hook(forward_hook)
    try:
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logit, _ = model(x)
            model.zero_grad(set_to_none=True)
            logit.sum().backward()
    finally:
        handle.remove()
    act, grad = store["act"].detach(), store["grad"].detach()
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    flat = cam.flatten(1)
    low = flat.min(1).values.view(-1, 1, 1)
    high = flat.max(1).values.view(-1, 1, 1)
    return ((cam - low) / (high - low + 1e-8)).cpu().numpy()


# --------------------------------------------------------------------------- Conv. Autoencoder
def _down(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 4, 2, 1, bias=False), nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2, True))


def _up(c_in, c_out):
    return nn.Sequential(nn.ConvTranspose2d(c_in, c_out, 4, 2, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(True))


class ConvAutoencoder(nn.Module):
    """224 -> 7x7 bottleneck -> 224. Trained on good images only."""

    def __init__(self, latent=cfg.AE_LATENT):
        super().__init__()
        self.latent = latent
        self.encoder = nn.Sequential(
            _down(3, 32), _down(32, 64), _down(64, 128), _down(128, 256), _down(256, 256),
            nn.Conv2d(256, latent, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent, 256, 1), nn.ReLU(True),
            _up(256, 256), _up(256, 128), _up(128, 64), _up(64, 32),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


@torch.no_grad()
def ae_maps(model, x):
    """Returns (anomaly maps (B,H,W) numpy, reconstruction (B,3,H,W) tensor)."""
    model.eval()
    recon = model(x)
    error = ((x - recon) ** 2).mean(1).cpu().numpy()
    return _blur(error), recon


def save_ae(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"latent": model.latent, "state": copy.deepcopy(model.state_dict())}, path)


def load_ae(path, device=DEVICE):
    ckpt = torch.load(path, map_location="cpu")
    model = ConvAutoencoder(ckpt["latent"])
    model.load_state_dict(ckpt["state"])
    return model.to(device).eval()


# --------------------------------------------------------------------------- PatchCore (own light version)
def greedy_coreset(features, n_select, seed=0, proj_dim=128):
    n, d = features.shape
    if n_select >= n:
        return features
    generator = torch.Generator().manual_seed(seed)
    projection = (torch.randn(d, proj_dim, generator=generator) / proj_dim ** 0.5).to(features.device)
    z = features @ projection
    chosen = [int(torch.randint(n, (1,), generator=generator))]
    min_dist = ((z - z[chosen[-1]]) ** 2).sum(1)
    for _ in range(n_select - 1):
        index = int(torch.argmax(min_dist))
        chosen.append(index)
        min_dist = torch.minimum(min_dist, ((z - z[index]) ** 2).sum(1))
    return features[torch.tensor(chosen, device=features.device)]


class PatchCore(nn.Module):
    """Own light implementation in PyTorch (no Anomalib package).
    Frozen ImageNet ResNet18 (layer2+layer3) patch features + memory bank of GOOD patches.
    Anomaly score of a patch = distance to its nearest neighbour in the bank."""

    def __init__(self, pretrained=True):
        super().__init__()
        net = _resnet18(pretrained)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3 = net.layer1, net.layer2, net.layer3
        for param in self.parameters():
            param.requires_grad_(False)
        self.eval()
        self.bank = None

    @torch.no_grad()
    def features(self, x):
        x = self.layer1(self.stem(x))
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], dim=1)  # (B, 384, 28, 28)

    @torch.no_grad()
    def fit(self, loader, ratio=cfg.PATCHCORE_RATIO, max_bank=cfg.PATCHCORE_MAX_BANK, seed=cfg.SEED):
        device = next(self.parameters()).device
        chunks = []
        for batch in loader:
            f = self.features(batch["image"].to(device))
            chunks.append(f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]).cpu())
        features = torch.cat(chunks).to(device)
        n_select = min(max_bank, max(1, int(len(features) * ratio)))
        self.bank = greedy_coreset(features, n_select, seed)
        return len(features), len(self.bank)

    @torch.no_grad()
    def maps(self, x):
        f = self.features(x)
        batch, channels, height, width = f.shape
        queries = f.permute(0, 2, 3, 1).reshape(-1, channels)
        bank = self.bank.to(queries.device)
        dist = torch.cat([
            torch.cdist(queries[i:i + 4096], bank).min(dim=1).values
            for i in range(0, len(queries), 4096)
        ])
        m = dist.view(batch, 1, height, width)
        m = F.interpolate(m, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        return _blur(m.cpu().numpy())

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {k: v.cpu() for k, v in self.state_dict().items()}
        torch.save({"backbone": state, "bank": self.bank.cpu()}, path)

    @staticmethod
    def load(path, device=DEVICE):
        ckpt = torch.load(path, map_location="cpu")
        model = PatchCore(pretrained=False)
        model.load_state_dict(ckpt["backbone"])
        model.bank = ckpt["bank"].to(device)
        return model.to(device).eval()
