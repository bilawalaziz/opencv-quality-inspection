"""Image preprocessing steps: one small function per technique.

Binary images are uint8 with 255 for foreground and 0 for background.
"""

from __future__ import annotations

import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    """Single-channel uint8 view of the input.

    The cameras deliver BGR (or BGRA); every later step works on intensity only, so colour is
    dropped once, here.
    """
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"unsupported image shape {image.shape}")
    if gray.dtype != np.uint8:
        raise ValueError(f"unsupported image dtype {gray.dtype}; expected uint8")
    return gray


def gaussian_blur(gray: np.ndarray, kernel_size: int) -> np.ndarray:
    """Gaussian blur, to suppress sensor noise before thresholding (sigma follows the kernel size)."""
    return cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)


def otsu_threshold(gray: np.ndarray) -> tuple[float, np.ndarray]:
    """Global threshold chosen by Otsu's method, so the part/belt split needs no hand-tuned value.

    Returns the threshold level and the binary image (bright pixels are 255).
    """
    level, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(level), binary


def class_contrast(gray: np.ndarray, binary: np.ndarray) -> float:
    """Difference between the mean grey level of the bright and the dark class of a binary split.

    Otsu splits any image in two, even a bare belt with a lighting gradient; a real part/belt split
    has a large contrast, a split of noise or gradient a small one. Returns 0 when a class is empty.
    """
    bright = gray[binary > 0]
    dark = gray[binary == 0]
    if bright.size == 0 or dark.size == 0:
        return 0.0
    return float(bright.mean()) - float(dark.mean())


def adaptive_threshold(gray: np.ndarray, block_size: int, c: float) -> np.ndarray:
    """Pixels darker than their local mean (over `block_size` squared) by more than `c` become 255.

    A local reference follows the lighting gradient, where one global level would not.
    """
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block_size, c)


def _kernel(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def morph_open(binary: np.ndarray, kernel_size: int) -> np.ndarray:
    """Erosion then dilation: removes foreground specks smaller than the kernel."""
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, _kernel(kernel_size))


def morph_close(binary: np.ndarray, kernel_size: int) -> np.ndarray:
    """Dilation then erosion: fills background gaps smaller than the kernel and joins nearby pieces."""
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, _kernel(kernel_size))


def erode(binary: np.ndarray, radius_px: int) -> np.ndarray:
    """Shrink the foreground by `radius_px` on every side."""
    return cv2.erode(binary, _kernel(2 * radius_px + 1))


def dilate(binary: np.ndarray, radius_px: int) -> np.ndarray:
    """Grow the foreground by `radius_px` on every side."""
    return cv2.dilate(binary, _kernel(2 * radius_px + 1))
