import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from splatframe.gui import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication(sys.argv)


def test_window_builds_and_accepts_a_source(app, tmp_path):
    w = MainWindow()
    assert not w.start.isEnabled()
    w.set_source(str(tmp_path))
    assert w.start.isEnabled()
    assert w.mode.count() == 2
    assert w.count.value() == 0


def test_worker_writes_frames(app, tmp_path):
    import numpy as np
    import cv2

    src = tmp_path / "imgs"
    src.mkdir()
    rng = np.random.default_rng(0)
    for i in range(6):
        base = (rng.random((120, 160, 3)) * 255).astype(np.uint8)
        img = base if i % 2 == 0 else cv2.GaussianBlur(base, (0, 0), 3)
        cv2.imwrite(str(src / f"f_{i}.png"), img)

    out = tmp_path / "out"
    from splatframe.gui import Worker
    opts = {"source": str(src), "out": str(out), "mode": "window", "count": 3,
            "window": 0.5, "analyze_width": 160, "gpu": False, "dedupe": False,
            "colmap": False, "max_exposure": None, "min_sharpness": None,
            "fmt": "png", "quality": 2}
    w = Worker(opts)
    got = {}
    w.done.connect(lambda info: got.update(info))
    w.failed.connect(lambda msg: got.setdefault("error", msg))
    w.run()                                    # run synchronously for the test
    assert "error" not in got, got.get("error")
    assert got["stats"]["picked"] == 3
    assert len(os.listdir(out)) >= 3
