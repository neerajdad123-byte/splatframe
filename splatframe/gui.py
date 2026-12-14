"""SplatFrame - a small Windows desktop app for picking training frames."""
import os
import subprocess
import sys

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QMainWindow, QProgressBar,
                               QPushButton, QSpinBox, QVBoxLayout, QWidget)

from . import pipeline

STYLE = """
QWidget { background: #1e1f22; color: #dcdcdc; font-size: 10.5pt; font-family: 'Segoe UI'; }
QFrame#drop { border: 2px dashed #4a4d55; border-radius: 10px; background: #232529; }
QFrame#drop[active="true"] { border-color: #4f8cff; background: #26303f; }
QPushButton { background: #2f3238; border: 1px solid #3c4048; border-radius: 6px; padding: 7px 14px; }
QPushButton:hover { background: #3a3e46; }
QPushButton:disabled { color: #6a6d73; background: #26282c; }
QPushButton#primary { background: #4f8cff; color: #0b1220; font-weight: 600; border: none; }
QPushButton#primary:hover { background: #6ba0ff; }
QProgressBar { border: 1px solid #3c4048; border-radius: 6px; text-align: center; background: #26282c; height: 18px; }
QProgressBar::chunk { background: #4f8cff; border-radius: 5px; }
QSpinBox, QDoubleSpinBox, QComboBox { background: #26282c; border: 1px solid #3c4048; border-radius: 5px; padding: 4px 6px; }
QListWidget { background: #232529; border: 1px solid #3c4048; border-radius: 8px; }
QLabel#hint { color: #8b8f96; }
"""


class Worker(QThread):
    progress = Signal(int, int)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, opts):
        super().__init__()
        self.opts = opts

    def run(self):
        o = self.opts
        try:
            result = pipeline.analyze(
                o["source"], analyze_width=o["analyze_width"],
                use_gpu=o["gpu"], progress_cb=lambda d, t: self.progress.emit(d, t))
            idx, stats = pipeline.choose(
                result, count=o["count"] or None, mode=o["mode"], window_sec=o["window"],
                max_exposure=o["max_exposure"], min_sharpness_pct=o["min_sharpness"],
                dedupe_distance=None if not o["dedupe"] else 4)
            written = pipeline.write_selection(result, idx, o["out"], o["source"],
                                               ext=o["fmt"], quality=o["quality"])
            if o["colmap"]:
                pipeline.run_colmap(o["out"], o["out"])
            self.done.emit({"written": written, "stats": stats, "engine": result["engine"],
                            "scanned": result["count"], "out": o["out"]})
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")


class DropArea(QFrame):
    dropped = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("drop")
        self.setAcceptDrops(True)
        self.setMinimumHeight(120)
        lay = QVBoxLayout(self)
        self.label = QLabel("Drop a video file or a folder of images here")
        self.label.setAlignment(Qt.AlignCenter)
        sub = QLabel("mp4 · mov · mkv · avi · png · jpg folders")
        sub.setObjectName("hint")
        sub.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.label)
        lay.addWidget(sub)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self.setProperty("active", True)
            self.style().unpolish(self)
            self.style().polish(self)

    def dragLeaveEvent(self, e):
        self.setProperty("active", False)
        self.style().unpolish(self)
        self.style().polish(self)

    def dropEvent(self, e):
        self.setProperty("active", False)
        self.style().unpolish(self)
        self.style().polish(self)
        urls = e.mimeData().urls()
        if urls:
            self.dropped.emit(urls[0].toLocalFile())


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SplatFrame — best frames for Gaussian splatting")
        self.resize(1080, 720)
        self.setStyleSheet(STYLE)
        self.worker = None
        self.source = None

        root = QWidget()
        self.setCentralWidget(root)
        lay = QVBoxLayout(root)
        lay.setContentsMargins(18, 18, 18, 18)
        lay.setSpacing(12)

        title = QLabel("SplatFrame")
        title.setStyleSheet("font-size: 20pt; font-weight: 700;")
        subtitle = QLabel("Sharpest frame per time window — better input for Postshot, Brush, LichtFeld, gsplat, nerfstudio.")
        subtitle.setObjectName("hint")
        lay.addWidget(title)
        lay.addWidget(subtitle)

        self.drop = DropArea()
        self.drop.dropped.connect(self.set_source)
        lay.addWidget(self.drop)

        row = QHBoxLayout()
        self.browse = QPushButton("Browse…")
        self.browse.clicked.connect(self.pick_source)
        self.path_label = QLabel("no source selected")
        self.path_label.setObjectName("hint")
        row.addWidget(self.browse)
        row.addWidget(self.path_label, 1)
        lay.addLayout(row)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        self.mode = QComboBox(); self.mode.addItems(["Sharpest per window", "Global best"])
        self.count = QSpinBox(); self.count.setRange(0, 100000); self.count.setValue(0)
        self.count.setSpecialValueText("auto (2/sec)")
        self.window = QDoubleSpinBox(); self.window.setRange(0.1, 5.0); self.window.setSingleStep(0.1)
        self.window.setValue(0.5); self.window.setSuffix(" s")
        self.width = QSpinBox(); self.width.setRange(0, 4096); self.width.setValue(480)
        self.width.setSpecialValueText("full res")
        self.exposure = QDoubleSpinBox(); self.exposure.setRange(0, 1); self.exposure.setSingleStep(0.05)
        self.exposure.setValue(0.0); self.exposure.setSpecialValueText("off")
        self.sharp_pct = QSpinBox(); self.sharp_pct.setRange(0, 90); self.sharp_pct.setValue(0)
        self.sharp_pct.setSpecialValueText("off")
        self.gpu = QCheckBox("GPU"); self.gpu.setChecked(True)
        self.dedupe = QCheckBox("Drop duplicates"); self.dedupe.setChecked(True)
        self.colmap = QCheckBox("Run COLMAP after")

        fields = [("Selection", self.mode), ("Frame count", self.count), ("Window", self.window),
                  ("Score at width", self.width), ("Max exposure", self.exposure),
                  ("Drop worst %", self.sharp_pct)]
        for i, (label, w) in enumerate(fields):
            grid.addWidget(QLabel(label), i // 3, (i % 3) * 2)
            grid.addWidget(w, i // 3, (i % 3) * 2 + 1)
        opts = QHBoxLayout()
        opts.addWidget(self.gpu); opts.addWidget(self.dedupe); opts.addWidget(self.colmap); opts.addStretch(1)
        lay.addLayout(grid)
        lay.addLayout(opts)

        self.start = QPushButton("Select Best Frames")
        self.start.setObjectName("primary")
        self.start.clicked.connect(self.start_job)
        self.start.setEnabled(False)
        lay.addWidget(self.start)

        self.progress = QProgressBar(); self.progress.setRange(0, 100); self.progress.setValue(0)
        lay.addWidget(self.progress)
        self.status = QLabel("Drop a video to begin.")
        self.status.setObjectName("hint")
        lay.addWidget(self.status)

        self.results = QListWidget()
        self.results.setViewMode(QListWidget.IconMode)
        self.results.setIconSize(QPixmap(160, 160).size())
        self.results.setResizeMode(QListWidget.Adjust)
        self.results.setSpacing(6)
        lay.addWidget(self.results, 1)

        self.open_btn = QPushButton("Open output folder")
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(self.open_out)
        lay.addWidget(self.open_btn)

    # --- actions -----------------------------------------------------------
    def pick_source(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a video", "",
            "Videos (*.mp4 *.mov *.mkv *.avi *.webm);;All files (*)")
        if not path:
            path = QFileDialog.getExistingDirectory(self, "…or choose an image folder")
        if path:
            self.set_source(path)

    def set_source(self, path):
        if not path:
            return
        self.source = path
        self.path_label.setText(path)
        self.start.setEnabled(True)
        self.status.setText("Ready.")

    def start_job(self):
        if not self.source or self.worker:
            return
        stem = os.path.splitext(os.path.basename(self.source.rstrip("\\/")))[0] or "out"
        out = os.path.join(os.getcwd(), "splatframe_out", stem)
        opts = {
            "source": self.source, "out": out,
            "mode": "window" if self.mode.currentIndex() == 0 else "global",
            "count": self.count.value(), "window": self.window.value(),
            "analyze_width": self.width.value(), "gpu": self.gpu.isChecked(),
            "dedupe": self.dedupe.isChecked(), "colmap": self.colmap.isChecked(),
            "max_exposure": self.exposure.value() or None,
            "min_sharpness": self.sharp_pct.value() or None,
            "fmt": "png", "quality": 2,
        }
        self.results.clear()
        self.open_btn.setEnabled(False)
        self.start.setEnabled(False)
        self.progress.setValue(0)
        self.status.setText("Scanning frames…")

        self.worker = Worker(opts)
        self.worker.progress.connect(self.on_progress)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()

    def on_progress(self, done, total):
        self.progress.setMaximum(max(total, 1))
        self.progress.setValue(done)
        self.status.setText(f"Scanning {done}/{total} …")

    def on_done(self, info):
        self.worker = None
        self.start.setEnabled(True)
        self.progress.setValue(self.progress.maximum())
        st = info["stats"]
        self.status.setText(
            f"Kept {st['picked']} of {info['scanned']} frames "
            f"(asked {st['requested']}) · scored on {info['engine']} · {info['out']}")
        self.open_btn.setEnabled(True)
        self._last_out = info["out"]
        for path in info["written"][:200]:
            item = QListWidgetItem(QIcon(QPixmap(path)), os.path.basename(path))
            item.setToolTip(path)
            self.results.addItem(item)

    def on_failed(self, msg):
        self.worker = None
        self.start.setEnabled(True)
        self.status.setText("Failed: " + msg)

    def open_out(self):
        out = getattr(self, "_last_out", None)
        if out and os.path.isdir(out):
            if sys.platform.startswith("win"):
                os.startfile(out)  # noqa: S606
            else:
                subprocess.Popen(["xdg-open", out])


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("SplatFrame")
    w = MainWindow()
    w.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
