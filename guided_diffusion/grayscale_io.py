"""Grayscale image load + normalize helpers for PNG/JPG slice loaders."""

from PIL import Image

from .image_datasets import center_crop_arr


def normalize_image(arr):
    """Map uint8 grayscale to [-1, 1] float."""
    arr = arr.astype("float32")
    if arr.max() > 1.0:
        arr = arr / 127.5 - 1.0
    return arr


def load_grayscale(path, image_size):
    pil = Image.open(path).convert("L")
    arr = center_crop_arr(pil, image_size)
    return normalize_image(arr)
