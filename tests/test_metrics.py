import numpy as np

from splatframe.metrics import exposure_penalty, linear_luma, sharpness


def _noise(seed=0, size=256):
    rng = np.random.default_rng(seed)
    return (rng.random((size, size, 3)) * 255).astype(np.uint8)


def test_blur_reduces_sharpness():
    import cv2
    img = _noise()
    blurred = cv2.GaussianBlur(img, (0, 0), 3)
    assert sharpness(img) > sharpness(blurred) * 3


def test_flat_image_has_zero_sharpness():
    assert sharpness(np.full((64, 64, 3), 128, np.uint8)) == 0.0


def test_luma_is_linear_and_weighted():
    white = np.full((8, 8, 3), 255, np.uint8)
    assert np.allclose(linear_luma(white), 1.0, atol=1e-5)
    green = np.zeros((8, 8, 3), np.uint8)
    green[:, :, 1] = 255                      # BGR: green channel
    assert np.allclose(linear_luma(green), 0.7152, atol=1e-4)


def test_exposure_penalty_flags_black_and_blown():
    black = np.zeros((32, 32, 3), np.uint8)
    blown = np.full((32, 32, 3), 255, np.uint8)
    mid = np.full((32, 32, 3), 120, np.uint8)
    assert exposure_penalty(black) > exposure_penalty(mid)
    assert exposure_penalty(blown) > exposure_penalty(mid)
