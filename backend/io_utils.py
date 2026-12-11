from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def read_rgb(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imdecode(data, flags)
    if image is None:
        raise ValueError(f"cannot decode image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_gray(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"cannot decode image: {path}")
    return image


def read_mask_binary(path):
    array = np.array(Image.open(path))
    if array.ndim == 3:
        array = array.any(axis=-1)
    return (array != 0).astype(np.uint8) * 255


def _write(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"cannot encode image: {path}")
    buffer.tofile(str(path))


def write_png(path, image_rgb):
    _write(path, cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def write_gray_png(path, image_gray):
    _write(path, image_gray)
