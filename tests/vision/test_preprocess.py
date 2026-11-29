"""T4: the preprocessing steps do what their names say."""

import cv2
import numpy as np
import pytest

from qcinspect.vision import preprocess


def test_to_gray_converts_bgr_and_passes_grey_through():
    bgr = np.zeros((4, 5, 3), np.uint8)
    bgr[..., 1] = 200  # pure green
    assert preprocess.to_gray(bgr).shape == (4, 5)
    grey = np.full((4, 5), 7, np.uint8)
    assert preprocess.to_gray(grey) is grey
    with pytest.raises(ValueError, match="uint8"):
        preprocess.to_gray(np.zeros((4, 5), np.float32))


def test_gaussian_blur_smooths_a_single_bright_pixel():
    gray = np.zeros((9, 9), np.uint8)
    gray[4, 4] = 255
    blurred = preprocess.gaussian_blur(gray, 3)
    assert blurred[4, 4] < 255
    assert blurred[4, 5] > 0


def test_otsu_threshold_splits_two_populations():
    gray = np.full((20, 20), 30, np.uint8)
    gray[:, 10:] = 170
    level, binary = preprocess.otsu_threshold(gray)
    assert 30 <= level < 170
    assert np.array_equal(binary[:, 10:], np.full((20, 10), 255))
    assert not binary[:, :10].any()


def test_adaptive_threshold_finds_a_dark_spot_on_a_lighting_gradient():
    ramp = np.tile(np.linspace(100, 200, 100, dtype=np.float32), (100, 1))
    gray = ramp.astype(np.uint8)
    gray[50, 50] -= 40
    binary = preprocess.adaptive_threshold(gray, block_size=15, c=10)
    assert binary[50, 50] == 255
    assert np.count_nonzero(binary) == 1  # the ramp itself is not flagged


def test_opening_removes_specks_and_keeps_blocks():
    binary = np.zeros((30, 30), np.uint8)
    binary[10:20, 10:20] = 255
    binary[2, 2] = 255
    opened = preprocess.morph_open(binary, 3)
    assert opened[2, 2] == 0
    assert opened[15, 15] == 255


def test_closing_fills_small_gaps():
    binary = np.zeros((30, 30), np.uint8)
    binary[10:20, 10:20] = 255
    binary[15, 15] = 0
    assert preprocess.morph_close(binary, 3)[15, 15] == 255


def test_erode_and_dilate_move_the_edge_by_the_radius():
    binary = np.zeros((40, 40), np.uint8)
    binary[10:30, 10:30] = 255
    assert np.count_nonzero(preprocess.erode(binary, 2)) == 16 * 16
    assert np.count_nonzero(preprocess.dilate(binary, 2)) > np.count_nonzero(binary)
    assert cv2.countNonZero(preprocess.dilate(binary, 2)[:, :7]) == 0
