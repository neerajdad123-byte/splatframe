"""Optional CUDA scoring. Falls back to numpy when torch/CUDA is unavailable."""
import numpy as np

from .metrics import exposure_penalty, sharpness

_STATE = {"checked": False, "torch": None}


def torch_device():
    """Return 'cuda', 'mps', 'cpu' or None if torch isn't installed."""
    if not _STATE["checked"]:
        _STATE["checked"] = True
        try:
            import torch  # noqa: F401
            _STATE["torch"] = torch
        except Exception:
            _STATE["torch"] = None
    t = _STATE["torch"]
    if t is None:
        return None
    if t.cuda.is_available():
        return "cuda"
    if getattr(t.backends, "mps", None) and t.backends.mps.is_available():
        return "mps"
    return "cpu"


class BatchScorer:
    """Score a batch of BGR uint8 frames: sharpness (Laplacian std) + exposure."""

    def __init__(self, use_gpu=True):
        self.device = torch_device() if use_gpu else None
        self._kernel = None

    @property
    def name(self):
        return self.device or "numpy"

    def __call__(self, frames):
        if self.device in (None, "cpu"):
            return [sharpness(f) for f in frames], [exposure_penalty(f) for f in frames]
        return self._torch(frames)

    def _torch(self, frames):
        import torch
        if len({f.shape for f in frames}) > 1:
            sharp, exposure = [], []
            for f in frames:
                s, e = self._torch([f])
                sharp += s
                exposure += e
            return sharp, exposure
        if self._kernel is None:
            k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
                             dtype=torch.float32, device=self.device).view(1, 1, 3, 3)
            self._kernel = k
        # BGR uint8 -> float [0,1] -> linear light
        x = torch.from_numpy(np.stack(frames)).to(self.device, non_blocking=True).float() / 255.0
        lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
        b, g, r = lin[..., 0], lin[..., 1], lin[..., 2]
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b           # (B,H,W) linear
        # exposure penalty uses gamma-encoded luma, same as exposure_penalty()
        enc = 0.2126 * x[..., 2] + 0.7152 * x[..., 1] + 0.0722 * x[..., 0]
        clip = ((enc < 0.02) | (enc > 0.98)).float().mean(dim=(1, 2))
        mean = enc.mean(dim=(1, 2))
        exposure = clip + 0.5 * (mean - 0.45).abs()
        yv = y.unsqueeze(1)                                # (B,1,H,W)
        lap = torch.nn.functional.conv2d(yv, self._kernel).squeeze(1)
        sharp = lap.reshape(lap.shape[0], -1).std(dim=1)
        return sharp.cpu().tolist(), exposure.cpu().tolist()
