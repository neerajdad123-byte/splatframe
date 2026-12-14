"""SplatFrame - a small Windows desktop app for picking training frames.

Visual direction: a darkroom contact sheet. Warm charcoal instead of black,
amber safelight accent, monospace frame counters under every frame.
"""
import os
import subprocess
import sys

from PySide6.QtCore import QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import (QColor, QGuiApplication, QIcon, QKeySequence, QPainter,
                           QPainterPath, QPen, QPixmap, QShortcut)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QMainWindow, QProgressBar,
                               QPushButton, QSizePolicy, QSpinBox, QVBoxLayout, QWidget)

from . import pipeline

BG = "#14120f"
PANEL = "#1b1815"
PANEL_HI = "#221e1a"
LINE = "#332d26"
TEXT = "#ece5da"
MUTED = "#958c7f"
ACCENT = "#e8a54b"
UI_FONT = "Segoe UI"
MONO_FONT = "Consolas"

STYLE = f"""
QWidget {{ background: {BG}; color: {TEXT}; font-family: '{UI_FONT}'; font-size: 10pt; }}
QLabel {{ background: transparent; }}
QLabel#wordmark {{ font-size: 22pt; font-weight: 600; letter-spacing: 0.5px; }}
QLabel#tagline {{ color: {MUTED}; font-size: 9.5pt; }}
QLabel#field {{ color: {MUTED}; font-size: 9pt; }}
QLabel#counter {{ color: {ACCENT}; font-family: '{MONO_FONT}'; font-size: 9.5pt; }}
QLabel#status {{ color: {MUTED}; font-family: '{MONO_FONT}'; font-size: 9pt; }}
QLabel#dropTitle {{ color: {TEXT}; font-size: 11pt; }}
QLabel#dropHint {{ color: {MUTED}; font-family: '{MONO_FONT}'; font-size: 8.5pt; }}

QFrame#panel {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; }}

QPushButton {{ background: {PANEL_HI}; border: 1px solid {LINE}; border-radius: 7px;
               padding: 7px 16px; color: {TEXT}; }}
QPushButton:hover {{ border-color: #4a4238; background: #272219; }}
QPushButton:pressed {{ background: #1d1915; }}
QPushButton:disabled {{ color: #5d564d; background: #1a1714; border-color: #262119; }}
QPushButton#primary {{ background: {ACCENT}; color: #1a1409; font-weight: 600; border: none;
                       padding: 10px 16px; }}
QPushButton#primary:hover {{ background: #f2b563; }}
QPushButton#primary:disabled {{ background: #4a3d28; color: #8d7c60; }}

QSpinBox, QDoubleSpinBox, QComboBox {{ background: {PANEL_HI}; border: 1px solid {LINE};
    border-radius: 6px; padding: 5px 8px; color: {TEXT}; font-family: '{MONO_FONT}'; font-size: 9.5pt; }}
QComboBox QAbstractItemView {{ background: {PANEL_HI}; border: 1px solid {LINE};
    selection-background-color: #3a3126; }}

QCheckBox {{ color: {TEXT}; spacing: 7px; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid {LINE};
    border-radius: 3px; background: {PANEL_HI}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}

QProgressBar {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 4px;
                height: 6px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}

QListWidget {{ background: transparent; border: none; outline: none; }}
QListWidget::item {{ color: {MUTED}; font-family: '{MONO_FONT}'; font-size: 8.5pt;
                     padding: 4px 2px 8px 2px; }}
QListWidget::item:selected {{ color: {TEXT}; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #3a332a; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
"""


def rounded_thumb(path, size=148, radius=7):
    src = QPixmap(path)
    if src.isNull():
        src = QPixmap(size, size)
        src.fill(QColor(PANEL_HI))
    src = src.scaled(size, size, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
    x = (src.width() - size) // 2
    y = (src.height() - size) // 2
    out = QPixmap(size, size)
    out.fill(Qt.transparent)
    p = QPainter(out)
    p.setRenderHint(QPainter.Antialiasing)
    p.setRenderHint(QPainter.SmoothPixmapTransform)
    clip = QPainterPath()
    clip.addRoundedRect(QRectF(0, 0, size, size), radius, radius)
    p.setClipPath(clip)
    p.drawPixmap(0, 0, src, x, y, size, size)
    p.end()
    return QIcon(out)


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
            if self.isInterruptionRequested():
                return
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
    """A viewfinder rectangle: dashed frame plus four corner marks."""
    dropped = Signal(str)

    def __init__(self):
        super().__init__()
        self._active = False
        self.setAcceptDrops(True)
        self.setMinimumHeight(132)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignCenter)
        lay.setSpacing(3)
        title = QLabel("Drop a video, or a folder of frames")
        title.setObjectName("dropTitle")
        title.setAlignment(Qt.AlignCenter)
        hint = QLabel("mp4  mov  mkv  avi  webm  ·  or an image folder")
        hint.setObjectName("dropHint")
        hint.setAlignment(Qt.AlignCenter)
        lay.addWidget(title)
        lay.addWidget(hint)

    def _set_active(self, on):
        if on != self._active:
            self._active = on
            self.update()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self._set_active(True)

    def dragLeaveEvent(self, _):
        self._set_active(False)

    def dropEvent(self, e):
        self._set_active(False)
        urls = e.mimeData().urls()
        if urls:
            self.dropped.emit(urls[0].toLocalFile())

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        color = QColor(ACCENT if self._active else "#6b5c45")
        p.setBrush(QColor("#1a1714" if not self._active else "#201b14"))
        pen = QPen(color, 1.2, Qt.DashLine)
        p.setPen(pen)
        p.drawRoundedRect(r, 10, 10)

        p.setPen(QPen(color, 2.2))
        arm = 20
        x0, y0, x1, y1 = r.left(), r.top(), r.right(), r.bottom()
        for (cx, cy, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            p.drawLine(QPointF(cx, cy), QPointF(cx + dx * arm, cy))
            p.drawLine(QPointF(cx, cy), QPointF(cx, cy + dy * arm))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SplatFrame")
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(980, screen.width() - 40), min(820, screen.height() - 40))
        self.setStyleSheet(STYLE)
        self.worker = None
        self.source = None
        self._last_out = None

        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addStretch(1)
        col = QWidget()
        col.setMaximumWidth(1060)
        col.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        outer.addWidget(col, 1)
        outer.addStretch(1)
        lay = QVBoxLayout(col)
        lay.setContentsMargins(26, 22, 26, 20)
        lay.setSpacing(16)

        # header
        head = QHBoxLayout()
        head.setSpacing(14)
        titles = QVBoxLayout()
        titles.setSpacing(1)
        mark = QLabel("SplatFrame")
        mark.setObjectName("wordmark")
        tag = QLabel("One sharp frame per time slot, ready for Postshot, Brush, LichtFeld, gsplat or nerfstudio.")
        tag.setObjectName("tagline")
        titles.addWidget(mark)
        titles.addWidget(tag)
        head.addLayout(titles)
        head.addStretch(1)
        self.counter = QLabel("—")
        self.counter.setObjectName("counter")
        self.counter.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        head.addWidget(self.counter, 0, Qt.AlignBottom)
        lay.addLayout(head)

        # drop + browse
        self.drop = DropArea()
        self.drop.dropped.connect(self.set_source)
        lay.addWidget(self.drop)

        row = QHBoxLayout()
        row.setSpacing(10)
        self.browse = QPushButton("Choose file…")
        self.browse.clicked.connect(self.pick_source)
        self.path_label = QLabel("nothing loaded yet")
        self.path_label.setObjectName("field")
        row.addWidget(self.browse)
        row.addWidget(self.path_label, 1)
        lay.addLayout(row)

        # options panel
        self.empty = QLabel("Kept frames will appear here, numbered by source frame.")
        self.empty.setObjectName("status")
        self.empty.setAlignment(Qt.AlignCenter)

        panel = QFrame()
        panel.setObjectName("panel")
        pg = QGridLayout(panel)
        pg.setContentsMargins(16, 14, 16, 14)
        pg.setHorizontalSpacing(14)
        pg.setVerticalSpacing(10)
        self.mode = QComboBox(); self.mode.addItems(["Sharpest per window", "Global best"])
        self.mode.setMinimumWidth(180)
        self.count = QSpinBox(); self.count.setRange(0, 100000); self.count.setValue(0)
        self.count.setSpecialValueText("auto")
        self.window = QDoubleSpinBox(); self.window.setRange(0.1, 5.0)
        self.window.setSingleStep(0.1); self.window.setValue(0.5); self.window.setSuffix(" s")
        self.width = QSpinBox(); self.width.setRange(0, 4096); self.width.setValue(480)
        self.width.setSpecialValueText("full")
        self.exposure = QDoubleSpinBox(); self.exposure.setRange(0, 1)
        self.exposure.setSingleStep(0.05); self.exposure.setValue(0.0)
        self.exposure.setSpecialValueText("off")
        self.sharp_pct = QSpinBox(); self.sharp_pct.setRange(0, 90); self.sharp_pct.setValue(0)
        self.sharp_pct.setSpecialValueText("off")

        fields = [("Selection", self.mode), ("Frames", self.count), ("Window", self.window),
                  ("Score at width", self.width), ("Max exposure", self.exposure),
                  ("Drop worst %", self.sharp_pct)]
        for i, (label, widget) in enumerate(fields):
            col = (i % 3) * 2
            r = i // 3
            lab = QLabel(label)
            lab.setObjectName("field")
            pg.addWidget(lab, r, col)
            pg.addWidget(widget, r, col + 1)
        toggles = QHBoxLayout()
        toggles.setSpacing(18)
        self.gpu = QCheckBox("GPU scoring"); self.gpu.setChecked(True)
        self.dedupe = QCheckBox("Merge duplicates"); self.dedupe.setChecked(True)
        self.colmap = QCheckBox("Run COLMAP after")
        for c in (self.gpu, self.dedupe, self.colmap):
            toggles.addWidget(c)
        toggles.addStretch(1)
        pg.addLayout(toggles, 2, 0, 1, 6)
        lay.addWidget(panel)

        self.start = QPushButton("Select frames")
        self.start.setObjectName("primary")
        self.start.clicked.connect(self.start_job)
        self.start.setEnabled(False)
        lay.addWidget(self.start)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        lay.addWidget(self.progress)

        self.status = QLabel("Waiting for footage.")
        self.status.setObjectName("status")
        lay.addWidget(self.status)

        lay.addWidget(self.empty, 1)
        self.results = QListWidget()
        self.results.setViewMode(QListWidget.IconMode)
        self.results.setIconSize(QPixmap(148, 148).size())
        self.results.setResizeMode(QListWidget.Adjust)
        self.results.setMovement(QListWidget.Static)
        self.results.setSpacing(10)
        self.results.setUniformItemSizes(True)
        self.results.setVisible(False)
        lay.addWidget(self.results, 1)

        foot = QHBoxLayout()
        self.open_btn = QPushButton("Open output folder")
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(self.open_out)
        foot.addStretch(1)
        foot.addWidget(self.open_btn)
        lay.addLayout(foot)

        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.pick_source)
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=self.start_job)

    # --- actions -----------------------------------------------------------
    def pick_source(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a video", "",
            "Video (*.mp4 *.mov *.mkv *.avi *.webm);;All files (*)")
        if not path:
            path = QFileDialog.getExistingDirectory(self, "…or choose a frame folder")
        if path:
            self.set_source(path)

    def set_source(self, path):
        if not path:
            return
        self.source = path
        name = os.path.basename(path.rstrip("\\/"))
        self.path_label.setText(name)
        self.path_label.setToolTip(path)
        self.start.setEnabled(True)
        self.status.setText("Ready. Press Select frames.")
        self.counter.setText("—")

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
        self.results.setVisible(False)
        self.empty.setVisible(True)
        self.empty.setText("Scoring…")
        self.open_btn.setEnabled(False)
        self.start.setEnabled(False)
        self.progress.setValue(0)
        self.status.setText("Scoring frames…")
        self.counter.setText("0")

        self.worker = Worker(opts)
        self.worker.progress.connect(self.on_progress)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()

    def on_progress(self, done, total):
        self.progress.setMaximum(max(total, 1))
        self.progress.setValue(done)
        self.counter.setText(f"{done:,} / {total:,}")

    def on_done(self, info):
        self.worker = None
        self.start.setEnabled(True)
        self.progress.setValue(self.progress.maximum())
        st = info["stats"]
        self.counter.setText(f"{st['picked']:,} / {info['scanned']:,}")
        self.status.setText(
            f"kept {st['picked']} of {info['scanned']} scored on {info['engine']} · {info['out']}")
        self.open_btn.setEnabled(True)
        self._last_out = info["out"]
        self.empty.setVisible(not info["written"])
        self.results.setVisible(bool(info["written"]))
        for path in info["written"][:200]:
            idx = os.path.basename(path).split(".")[0].split("_")[-1]
            item = QListWidgetItem(rounded_thumb(path), f"frame {idx}")
            item.setToolTip(path)
            item.setTextAlignment(Qt.AlignHCenter)
            self.results.addItem(item)

    def on_failed(self, msg):
        self.worker = None
        self.start.setEnabled(True)
        self.status.setText("failed · " + msg)

    def closeEvent(self, event):
        w = self.worker
        if w and w.isRunning():
            w.requestInterruption()
            if not w.wait(2000):
                w.terminate()
                w.wait(1000)
        event.accept()

    def open_out(self):
        if self._last_out and os.path.isdir(self._last_out):
            if sys.platform.startswith("win"):
                os.startfile(self._last_out)  # noqa: S606
            else:
                subprocess.Popen(["xdg-open", self._last_out])


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("SplatFrame")
    w = MainWindow()
    w.showMaximized()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
