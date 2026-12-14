"""Per-frame quality metrics used to rank candidate frames."""
import numpy as np

# sRGB EOTF -> linear light, for 8-bit inputs.
_SRGB_LUT = np.array(
    [((i / 255.0) / 12.92 if i / 255.0 <= 0.04045 else ((i / 255.0 + 0.055) / 1.055) ** 2.4)
     for i in range(256)], np.float32)


def linear_luma(bgr: np.ndarray) -> np.ndarray:
    """Rec.709 luminance in linear light from an 8-bit BGR image."""
    lin = _SRGB_LUT[bgr]
    return 0.2126 * lin[:, :, 2] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 0]


def sharpness(bgr: np.ndarray) -> float:
    """Postshot-compatible sharpness: std-dev of the 4-neighbour Laplacian of luma.

    Matches Image.Sharpness.sharpness in Postshot 1.1.69 (linear light, Rec.709).
    """
    y = linear_luma(bgr)
    lap = (4.0 * y[1:-1, 1:-1]
           - y[:-2, 1:-1] - y[2:, 1:-1] - y[1:-1, :-2] - y[1:-1, 2:])
    return float(lap.std())


def exposure_penalty(bgr: np.ndarray) -> float:
    """0 = well exposed, higher = worse. Clipped pixels plus mean-luma drift."""
    y = (0.2126 * bgr[:, :, 2] + 0.7152 * bgr[:, :, 1] + 0.0722 * bgr[:, :, 0]) / 255.0
    clipped = float(((y < 0.02) | (y > 0.98)).mean())
    return clipped + 0.5 * abs(float(y.mean()) - 0.45)


def dhash(bgr: np.ndarray, size: int = 8) -> int:
    """64-bit difference hash for duplicate detection."""
    import cv2
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")
