from dataclasses import dataclass

import cv2
import numpy as np

import config


@dataclass(frozen=True)
class PreprocessConfig:
    size: int = config.IMAGE_SIZE
    median_ksize: int = 0
    gaussian_ksize: int = 0
    clahe_clip: float = 0.0
    clahe_tiles: int = 8
    normalize: bool = True

    def __post_init__(self):
        for name in ("median_ksize", "gaussian_ksize"):
            value = getattr(self, name)
            if value and (value < 3 or value % 2 == 0):
                raise ValueError(f"{name} must be 0 or an odd number >= 3")


PRESETS = {
    "basic": PreprocessConfig(),
    "median": PreprocessConfig(median_ksize=3),
    "gaussian": PreprocessConfig(gaussian_ksize=3),
    "clahe": PreprocessConfig(clahe_clip=2.0),
    "full": PreprocessConfig(median_ksize=3, gaussian_ksize=3, clahe_clip=2.0),
}

_MEAN = np.array(config.IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
_STD = np.array(config.IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)


def resolve_preset(preset):
    if isinstance(preset, PreprocessConfig):
        return preset
    return PRESETS[preset]


def resize_image(image, size=config.IMAGE_SIZE):
    if image.shape[0] == size and image.shape[1] == size:
        return image
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def resize_mask(mask, size=config.IMAGE_SIZE):
    if mask.shape[0] != size or mask.shape[1] != size:
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA)
    return (mask > 127).astype(np.uint8) * 255


def denoise(image, cfg):
    if cfg.median_ksize:
        image = cv2.medianBlur(image, cfg.median_ksize)
    if cfg.gaussian_ksize:
        size = (cfg.gaussian_ksize, cfg.gaussian_ksize)
        image = cv2.GaussianBlur(image, size, 0)
    return image


def enhance_contrast(image, cfg):
    if not cfg.clahe_clip:
        return image
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    tiles = (cfg.clahe_tiles, cfg.clahe_tiles)
    clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=tiles)
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def preprocess_uint8(image, preset="basic"):
    cfg = resolve_preset(preset)
    image = resize_image(image, cfg.size)
    image = denoise(image, cfg)
    return enhance_contrast(image, cfg)


def to_array(image, preset="basic"):
    cfg = resolve_preset(preset)
    array = image.astype(np.float32).transpose(2, 0, 1) / 255.0
    if cfg.normalize:
        array = (array - _MEAN) / _STD
    return np.ascontiguousarray(array, dtype=np.float32)


def preprocess(image, preset="basic"):
    return to_array(preprocess_uint8(image, preset), preset)


def denormalize(array, preset="basic"):
    cfg = resolve_preset(preset)
    if cfg.normalize:
        array = array * _STD + _MEAN
    array = np.clip(array.transpose(1, 2, 0) * 255.0, 0, 255)
    return np.rint(array).astype(np.uint8)
