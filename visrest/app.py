"""Desktop app: open a photo or the webcam, restore it, compare before/after.

Run with:  python -m visrest app   (optionally followed by an image path)
"""
from __future__ import annotations

import os
import sys

import cv2

# opencv-python ships its own Qt plugins and points Qt at them; PySide6 must use its own
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
os.environ.pop("QT_QPA_FONTDIR", None)

import numpy as np  # noqa: E402
from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, Qt, QThreadPool, QTimer, Signal  # noqa: E402
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut  # noqa: E402
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout,  # noqa: E402
                               QGroupBox, QHBoxLayout, QLabel, QMainWindow, QPushButton,
                               QScrollArea, QSlider, QVBoxLayout, QWidget)

from .pipeline import Output, Params, limit_size, process  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = {"Dark sample": os.path.join(HERE, "samples", "dark_cat.jpg"),
           "Hazy sample": os.path.join(HERE, "samples", "hazy_coffee.jpg")}
ACCENT = QColor("#ff5a1f")


def to_pixmap(bgr: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())


class CompareView(QWidget):
    """Before/after view: drag the orange line to move the split."""

    def __init__(self):
        super().__init__()
        self.before: QPixmap | None = None
        self.after: QPixmap | None = None
        self.split = 0.5
        self.setMinimumSize(480, 360)
        self.setMouseTracking(False)

    def set_images(self, before: np.ndarray | None, after: np.ndarray | None):
        self.before = to_pixmap(before) if before is not None else None
        self.after = to_pixmap(after) if after is not None else None
        self.update()

    def _target(self) -> QRectF:
        pm = self.before or self.after
        w, h = self.width(), self.height()
        s = min(w / pm.width(), h / pm.height())
        tw, th = pm.width() * s, pm.height() * s
        return QRectF((w - tw) / 2, (h - th) / 2, tw, th)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#141517"))
        if self.before is None:
            p.setPen(QColor("#9ca0aa"))
            p.setFont(QFont("Sans", 14))
            p.drawText(self.rect(), Qt.AlignCenter,
                       "Open a photo, drop one here, or start the webcam")
            return
        r = self._target()
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawPixmap(r, self.before, QRectF(self.before.rect()))
        if self.after is not None:
            x = r.left() + self.split * r.width()
            p.save()
            p.setClipRect(QRectF(x, r.top(), r.right() - x, r.height()))
            p.drawPixmap(r, self.after, QRectF(self.after.rect()))
            p.restore()
            p.setPen(QPen(ACCENT, 3))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            p.setBrush(ACCENT)
            p.drawEllipse(QPointF(x, r.center().y()), 10, 10)
            p.setFont(QFont("Sans", 11, QFont.Bold))
            for text, left in (("BEFORE", True), ("AFTER", False)):
                tr = QRectF(r.left() + 10 if left else r.right() - 90, r.top() + 10, 80, 26)
                p.fillRect(tr, QColor(0, 0, 0, 160))
                p.setPen(QColor("white"))
                p.drawText(tr, Qt.AlignCenter, text)

    def _move(self, e):
        if self.before is None:
            return
        r = self._target()
        self.split = min(1.0, max(0.0, (e.position().x() - r.left()) / max(r.width(), 1)))
        self.update()

    mousePressEvent = _move
    mouseMoveEvent = _move


class Job(QRunnable):
    class Signals(QObject):
        done = Signal(int, object)

    def __init__(self, job_id, bgr, params, live):
        super().__init__()
        self.job_id, self.bgr, self.params, self.live = job_id, bgr, params, live
        self.signals = Job.Signals()

    def run(self):
        out = process(self.bgr, self.params, live=self.live)
        self.signals.done.emit(self.job_id, out)


def slider(lo, hi, value):
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(value)
    return s


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Visibility restoration: low light and haze")
        self.resize(1280, 760)
        self.setAcceptDrops(True)
        self.image: np.ndarray | None = None
        self.output: Output | None = None
        self.job_id = 0
        self.busy = False
        self.pending = False
        self.cap = None
        self.pool = QThreadPool.globalInstance()

        self.view = CompareView()
        side = QWidget()
        side.setFixedWidth(330)
        col = QVBoxLayout(side)

        title = QLabel("Visibility restoration")
        title.setFont(QFont("Sans", 16, QFont.Bold))
        col.addWidget(title)
        col.addWidget(QLabel("Low-light enhancement (LIME) and haze\nremoval (dark channel prior)."))

        row = QHBoxLayout()
        self.btn_open = QPushButton("Open photo…")
        self.btn_cam = QPushButton("Webcam")
        self.btn_cam.setCheckable(True)
        self.btn_save = QPushButton("Save result…")
        for b in (self.btn_open, self.btn_cam, self.btn_save):
            row.addWidget(b)
        col.addLayout(row)
        row2 = QHBoxLayout()
        for name in SAMPLES:
            b = QPushButton(name)
            b.clicked.connect(lambda _=False, n=name: self.load(SAMPLES[n]))
            row2.addWidget(b)
        col.addLayout(row2)

        self.mode = QComboBox()
        self.mode.addItems(["Auto", "Low light", "Dehaze"])
        form = QFormLayout()
        form.addRow("Mode", self.mode)
        col.addLayout(form)

        low = QGroupBox("Low light")
        lf = QFormLayout(low)
        self.gamma = slider(30, 100, 60)
        self.gamma_lbl = QLabel()
        self.denoise = QCheckBox("Remove noise after brightening")
        self.denoise.setChecked(True)
        self.dual = QCheckBox("Also fix over-exposed parts (DUAL)")
        lf.addRow(self.gamma_lbl, self.gamma)
        lf.addRow(self.denoise)
        lf.addRow(self.dual)
        col.addWidget(low)

        haze = QGroupBox("Haze")
        hf = QFormLayout(haze)
        self.omega = slider(50, 100, 95)
        self.patch = slider(2, 15, 7)          # window = 2 * value + 1
        self.t0 = slider(5, 30, 10)
        self.omega_lbl, self.patch_lbl, self.t0_lbl = QLabel(), QLabel(), QLabel()
        hf.addRow(self.omega_lbl, self.omega)
        hf.addRow(self.patch_lbl, self.patch)
        hf.addRow(self.t0_lbl, self.t0)
        col.addWidget(haze)

        self.info = QLabel("")
        self.info.setWordWrap(True)
        col.addWidget(self.info)

        col.addWidget(QLabel("How it was computed:"))
        self.map_imgs, self.map_txts = [], []
        for _ in range(2):
            img, txt = QLabel(), QLabel()
            img.setFixedHeight(150)
            img.setAlignment(Qt.AlignCenter)
            img.setStyleSheet("background:#141517")
            col.addWidget(img)
            col.addWidget(txt)
            self.map_imgs.append(img)
            self.map_txts.append(txt)
        col.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(350)
        central = QWidget()
        lay = QHBoxLayout(central)
        lay.addWidget(self.view, 1)
        lay.addWidget(scroll)
        self.setCentralWidget(central)
        self.statusBar().showMessage("Ready")

        self.debounce = QTimer(self, singleShot=True, interval=150)
        self.debounce.timeout.connect(self.submit)
        self.cam_timer = QTimer(self, interval=33)
        self.cam_timer.timeout.connect(self.grab_frame)

        self.btn_open.clicked.connect(self.open_dialog)
        self.btn_save.clicked.connect(self.save_dialog)
        self.btn_cam.toggled.connect(self.toggle_camera)
        self.mode.currentIndexChanged.connect(self.changed)
        for w in (self.gamma, self.omega, self.patch, self.t0):
            w.valueChanged.connect(self.changed)
        for w in (self.denoise, self.dual):
            w.toggled.connect(self.changed)
        QShortcut(QKeySequence.Open, self, self.open_dialog)
        QShortcut(QKeySequence.Save, self, self.save_dialog)
        self.update_labels()

    # ---- parameters ---------------------------------------------------
    def params(self) -> Params:
        return Params(mode=["auto", "lowlight", "dehaze"][self.mode.currentIndex()],
                      gamma=self.gamma.value() / 100, denoise=self.denoise.isChecked(),
                      dual=self.dual.isChecked(), omega=self.omega.value() / 100,
                      patch=2 * self.patch.value() + 1, t0=self.t0.value() / 100)

    def update_labels(self):
        p = self.params()
        self.gamma_lbl.setText(f"Brightness γ {p.gamma:.2f}")
        self.omega_lbl.setText(f"Haze removed ω {p.omega:.2f}")
        self.patch_lbl.setText(f"Patch {p.patch} px")
        self.t0_lbl.setText(f"Min. transmission {p.t0:.2f}")

    def changed(self, *_):
        self.update_labels()
        if self.image is not None and not self.btn_cam.isChecked():
            self.debounce.start()

    # ---- images -------------------------------------------------------
    def load(self, path):
        bgr = cv2.imread(path)
        if bgr is None:
            self.statusBar().showMessage(f"Cannot read {path}")
            return
        if self.btn_cam.isChecked():
            self.btn_cam.setChecked(False)
        self.image = limit_size(bgr, 1400)
        self.output = None
        self.view.set_images(self.image, None)
        self.statusBar().showMessage(os.path.basename(path))
        self.submit()

    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open photo", "", "Images (*.jpg *.jpeg *.png *.bmp *.tif *.webp)")
        if path:
            self.load(path)

    def save_dialog(self):
        if self.output is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save result", "restored.jpg", "Images (*.jpg *.png)")
        if path:
            cv2.imwrite(path, self.output.result)
            self.statusBar().showMessage(f"Saved {path}")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.load(e.mimeData().urls()[0].toLocalFile())

    # ---- processing in the background ---------------------------------
    def submit(self, live=False):
        if self.image is None:
            return
        if self.busy:
            self.pending = True
            return
        self.busy = True
        self.job_id += 1
        if not live:
            self.info.setText("Processing…")
        job = Job(self.job_id, self.image, self.params(), live)
        job.signals.done.connect(self.finished)
        self.pool.start(job)

    def finished(self, job_id, out: Output):
        self.busy = False
        self.output = out
        live = self.btn_cam.isChecked()
        self.view.set_images(self.image, out.result)
        name = {"lowlight": "Low-light enhancement", "dehaze": "Haze removal"}[out.method]
        self.info.setText(f"<b>{name}</b><br>{out.info}<br>{out.seconds * 1000:.0f} ms")
        for i in range(2):
            if i < len(out.maps):
                m, lbl = out.maps[i]
                self.map_imgs[i].setPixmap(to_pixmap(m).scaled(300, 150, Qt.KeepAspectRatio,
                                                               Qt.SmoothTransformation))
                self.map_txts[i].setText(lbl)
            else:
                self.map_imgs[i].clear()
                self.map_txts[i].setText("")
        if self.pending and not live:
            self.pending = False
            self.submit()

    # ---- webcam -------------------------------------------------------
    def toggle_camera(self, on):
        if on:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self.statusBar().showMessage("No webcam found")
                self.btn_cam.setChecked(False)
                return
            self.cam_timer.start()
            self.statusBar().showMessage("Webcam: live restoration (faster settings, no denoising)")
        else:
            self.cam_timer.stop()
            if self.cap is not None:
                self.cap.release()
                self.cap = None

    def grab_frame(self):
        ok, frame = self.cap.read() if self.cap is not None else (False, None)
        if not ok:
            return
        self.image = limit_size(frame, 480)
        if self.output is None:
            self.view.set_images(self.image, None)
        if not self.busy:
            self.submit(live=True)

    def closeEvent(self, e):
        self.toggle_camera(False)
        super().closeEvent(e)


def main(args=None):
    app = QApplication.instance() or QApplication(sys.argv[:1])
    win = MainWindow()
    win.show()
    if args:
        win.load(args[0])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
