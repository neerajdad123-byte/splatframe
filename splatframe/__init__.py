"""splatframe - pick the best frames from video for Gaussian splatting."""

__version__ = "0.1.0"

from .metrics import sharpness, exposure_penalty, dhash  # noqa: F401
from .select import select_window, select_global, dedupe  # noqa: F401
