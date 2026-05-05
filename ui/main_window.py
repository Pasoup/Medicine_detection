# =============================================================================
#  ui/main_window.py — Medicine Verification UI (PySide6 mockup)
#
#  Run standalone:  python ui/main_window.py
#  Run integrated:  python ui/main_window.py (calls pipeline when camera fires)
#
#  Aesthetic: dark clinical/lab — precise, utilitarian, trustworthy
# =============================================================================

import sys
import os
from datetime import datetime

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QListWidget, QListWidgetItem,
    QFrame, QSplitter, QScrollArea, QGraphicsDropShadowEffect,
    QSizePolicy, QSpacerItem, QStackedWidget,
)
from PySide6.QtCore import (
    Qt, QThread, Signal, QTimer, QPropertyAnimation,
    QEasingCurve, QRect, QSize,
)
from PySide6.QtGui import (
    QFont, QColor, QPalette, QPixmap, QPainter, QPen,
    QLinearGradient, QBrush, QFontDatabase, QIcon,
)

# ── Colour tokens ─────────────────────────────────────────────────────────────
C = {
    "bg":           "#0a0c0f",
    "surface":      "#111318",
    "surface2":     "#181c23",
    "border":       "#1e2530",
    "border_hi":    "#2a3444",
    "text":         "#e2e8f0",
    "text_dim":     "#64748b",
    "text_dimmer":  "#334155",
    "accent":       "#3b82f6",        # blue — primary action
    "accent_dim":   "#1d4ed8",
    "green":        "#22c55e",
    "green_dim":    "#15803d",
    "red":          "#ef4444",
    "red_dim":      "#991b1b",
    "amber":        "#f59e0b",
    "amber_dim":    "#92400e",
    "mono":         "#94a3b8",        # monospace label colour
}

# ── Stylesheet ─────────────────────────────────────────────────────────────────
STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {C['bg']};
    color: {C['text']};
    font-family: 'DM Sans', 'Segoe UI', sans-serif;
    font-size: 13px;
}}

QFrame#card {{
    background-color: {C['surface']};
    border: 1px solid {C['border']};
    border-radius: 10px;
}}

QFrame#card_hi {{
    background-color: {C['surface2']};
    border: 1px solid {C['border_hi']};
    border-radius: 10px;
}}

QLineEdit {{
    background-color: {C['surface2']};
    border: 1px solid {C['border']};
    border-radius: 6px;
    padding: 8px 12px;
    color: {C['text']};
    font-size: 13px;
    selection-background-color: {C['accent']};
}}
QLineEdit:focus {{
    border: 1px solid {C['accent']};
}}
QLineEdit::placeholder {{
    color: {C['text_dimmer']};
}}

QPushButton#primary {{
    background-color: {C['accent']};
    color: white;
    border: none;
    border-radius: 6px;
    padding: 9px 18px;
    font-weight: 600;
    font-size: 13px;
}}
QPushButton#primary:hover {{
    background-color: #60a5fa;
}}
QPushButton#primary:pressed {{
    background-color: {C['accent_dim']};
}}

QPushButton#danger {{
    background-color: transparent;
    color: {C['red']};
    border: 1px solid {C['red_dim']};
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 12px;
}}
QPushButton#danger:hover {{
    background-color: {C['red_dim']};
    color: white;
}}

QPushButton#ghost {{
    background-color: transparent;
    color: {C['text_dim']};
    border: 1px solid {C['border']};
    border-radius: 6px;
    padding: 8px 14px;
    font-size: 13px;
}}
QPushButton#ghost:hover {{
    border-color: {C['border_hi']};
    color: {C['text']};
}}

QPushButton#scan_btn {{
    background-color: {C['green_dim']};
    color: white;
    border: 1px solid {C['green']};
    border-radius: 8px;
    padding: 14px 28px;
    font-weight: 700;
    font-size: 15px;
    letter-spacing: 1px;
}}
QPushButton#scan_btn:hover {{
    background-color: {C['green']};
}}
QPushButton#scan_btn:disabled {{
    background-color: {C['surface2']};
    color: {C['text_dimmer']};
    border-color: {C['border']};
}}

QListWidget {{
    background-color: transparent;
    border: none;
    outline: none;
}}
QListWidget::item {{
    background-color: {C['surface2']};
    border: 1px solid {C['border']};
    border-radius: 6px;
    margin-bottom: 4px;
    padding: 10px 14px;
    color: {C['text']};
}}
QListWidget::item:selected {{
    background-color: {C['border_hi']};
    border-color: {C['accent']};
    color: {C['text']};
}}
QListWidget::item:hover {{
    border-color: {C['border_hi']};
}}

QScrollBar:vertical {{
    background: transparent;
    width: 4px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {C['border_hi']};
    border-radius: 2px;
    min-height: 30px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QLabel#section_title {{
    color: {C['text_dim']};
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
}}

QLabel#mono {{
    color: {C['mono']};
    font-family: 'JetBrains Mono', 'Consolas', 'Courier New', monospace;
    font-size: 11px;
}}

QSplitter::handle {{
    background-color: {C['border']};
    width: 1px;
}}
"""


# ── Pill badge widget ─────────────────────────────────────────────────────────

class Badge(QLabel):
    STYLES = {
        "HIGH":           (C["green"],   C["green_dim"],  "HIGH"),
        "MEDIUM":         (C["amber"],   C["amber_dim"],  "MEDIUM"),
        "LOW":            (C["amber"],   C["amber_dim"],  "LOW"),
        "NONE":           (C["red"],     C["red_dim"],    "UNVERIFIED"),
        "PENDING_REVIEW": (C["amber"],   C["amber_dim"],  "REVIEW"),
        "MATCHED":        (C["green"],   C["green_dim"],  "MATCHED"),
        "MISSING":        (C["red"],     C["red_dim"],    "MISSING"),
        "EXTRA":          (C["amber"],   C["amber_dim"],  "EXTRA"),
        "SCANNING":       (C["accent"],  C["accent_dim"], "SCANNING"),
    }

    def __init__(self, kind: str, parent=None):
        super().__init__(parent)
        fg, bg, label = self.STYLES.get(kind, (C["text_dim"], C["surface2"], kind))
        self.setText(label)
        self.setStyleSheet(f"""
            QLabel {{
                background-color: {bg};
                color: {fg};
                border: 1px solid {fg};
                border-radius: 4px;
                padding: 2px 8px;
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 1px;
            }}
        """)
        self.setFixedHeight(20)


# ── Expected medicine row ─────────────────────────────────────────────────────

class ExpectedRow(QWidget):
    removed = Signal(str)

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.name = name
        self._result_badge = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 8, 8)
        layout.setSpacing(10)

        # Bullet
        dot = QLabel("◆")
        dot.setStyleSheet(f"color: {C['accent']}; font-size: 8px;")
        dot.setFixedWidth(12)

        # Name
        self.name_lbl = QLabel(name.upper())
        self.name_lbl.setStyleSheet(f"""
            color: {C['text']};
            font-family: 'JetBrains Mono', 'Consolas', monospace;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.5px;
        """)

        # Status badge (hidden until scan)
        self.badge_container = QWidget()
        badge_layout = QHBoxLayout(self.badge_container)
        badge_layout.setContentsMargins(0, 0, 0, 0)

        # Remove button
        self.remove_btn = QPushButton("✕")
        self.remove_btn.setObjectName("danger")
        self.remove_btn.setFixedSize(26, 26)
        self.remove_btn.clicked.connect(lambda: self.removed.emit(self.name))

        layout.addWidget(dot)
        layout.addWidget(self.name_lbl, 1)
        layout.addWidget(self.badge_container)
        layout.addWidget(self.remove_btn)

        self.setStyleSheet(f"""
            QWidget {{
                background-color: {C['surface2']};
                border: 1px solid {C['border']};
                border-radius: 6px;
            }}
        """)
        self.setFixedHeight(46)

    def set_status(self, status: str):
        """Update the badge after a scan. status = MATCHED | MISSING | EXTRA | PENDING_REVIEW"""
        # Clear old badge
        for i in reversed(range(self.badge_container.layout().count())):
            w = self.badge_container.layout().itemAt(i).widget()
            if w:
                w.deleteLater()

        badge = Badge(status)
        self.badge_container.layout().addWidget(badge)

        # Highlight border on match status
        colours = {
            "MATCHED":        C["green_dim"],
            "MISSING":        C["red_dim"],
            "EXTRA":          C["amber_dim"],
            "PENDING_REVIEW": C["amber_dim"],
        }
        border = colours.get(status, C["border"])
        self.setStyleSheet(f"""
            QWidget {{
                background-color: {C['surface2']};
                border: 1px solid {border};
                border-radius: 6px;
            }}
        """)


# ── Result row (what scanner actually found) ──────────────────────────────────

class ResultRow(QWidget):
    def __init__(self, box_id: int, found_name: str,
                 confidence: str, layer4_note: str, parent=None):
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(10)

        box_lbl = QLabel(f"BOX {box_id}")
        box_lbl.setStyleSheet(f"""
            color: {C['text_dimmer']};
            font-family: 'JetBrains Mono', 'Consolas', monospace;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 1.5px;
        """)
        box_lbl.setFixedWidth(42)

        name_lbl = QLabel(found_name.upper() if found_name else "UNKNOWN")
        name_lbl.setStyleSheet(f"""
            color: {C['text']};
            font-family: 'JetBrains Mono', 'Consolas', monospace;
            font-size: 13px;
            font-weight: 700;
        """)

        badge = Badge(confidence if confidence else "NONE")

        top.addWidget(box_lbl)
        top.addWidget(name_lbl, 1)
        top.addWidget(badge)

        note_lbl = QLabel(layer4_note)
        note_lbl.setStyleSheet(f"color: {C['text_dim']}; font-size: 11px;")
        note_lbl.setWordWrap(True)

        layout.addLayout(top)
        layout.addWidget(note_lbl)

        self.setStyleSheet(f"""
            QWidget {{
                background-color: {C['surface']};
                border: 1px solid {C['border']};
                border-radius: 8px;
            }}
        """)


# ── Live camera thread ────────────────────────────────────────────────────────

class CameraThread(QThread):
    """
    Reads frames from the webcam continuously and emits them as QPixmap.
    Runs independently of the scan pipeline — always on while the app is open.
    """
    frame_ready    = Signal(object)   # emits raw numpy frame (BGR)
    camera_error   = Signal(str)

    def __init__(self, cam_index: int = 0, width: int = 1280, height: int = 720):
        super().__init__()
        self._cam_index = cam_index
        self._width     = width
        self._height    = height
        self._running   = False

    def run(self):
        import cv2
        self._running = True
        cap = cv2.VideoCapture(self._cam_index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self._width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # always get latest frame

        if not cap.isOpened():
            self.camera_error.emit(f"Cannot open camera index {self._cam_index}")
            return

        while self._running:
            ret, frame = cap.read()
            if ret:
                self.frame_ready.emit(frame)
            self.msleep(33)   # ~30 fps

        cap.release()

    def stop(self):
        self._running = False
        self.wait()


# ── Camera view widget ────────────────────────────────────────────────────────

class CameraView(QLabel):
    """
    Displays the live camera feed continuously.
    When a scan completes, freezes on the annotated result image.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumHeight(300)
        self.setStyleSheet(f"""
            QLabel {{
                background-color: {C['surface']};
                border: 1px solid {C['border']};
                border-radius: 10px;
            }}
        """)
        self._frozen    = False   # True while showing annotated result
        self._overlay   = False   # True while scanning (draws indicator)
        self._last_frame = None

        # Scanning overlay pulse timer
        self._pulse_timer = QTimer()
        self._pulse_timer.timeout.connect(self._pulse)
        self._pulse_on = False

        self.setText("Starting camera…")
        self.setStyleSheet(f"""
            QLabel {{
                background-color: {C['surface']};
                border: 1px dashed {C['border_hi']};
                border-radius: 10px;
                color: {C['text_dim']};
                font-size: 13px;
            }}
        """)

    def update_frame(self, frame):
        """Called by CameraThread every ~33ms with a raw BGR numpy frame."""
        if self._frozen:
            return   # don't overwrite the annotated result

        import cv2
        self._last_frame = frame.copy()

        h, w = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Draw a small scanning indicator in the corner when active
        if self._overlay:
            indicator = "● SCANNING" if self._pulse_on else "○ SCANNING"
            cv2.putText(rgb, indicator, (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (59, 130, 246), 2)

        qimg   = self._to_qimage(rgb, w, h)
        pixmap = QPixmap.fromImage(qimg)
        self.setPixmap(
            pixmap.scaled(self.size(), Qt.KeepAspectRatio,
                          Qt.SmoothTransformation)
        )
        self.setText("")   # clear any placeholder text

    def _to_qimage(self, rgb_frame, w, h):
        from PySide6.QtGui import QImage
        bytes_per_line = 3 * w
        return QImage(rgb_frame.data, w, h,
                      bytes_per_line, QImage.Format_RGB888).copy()

    def start_scan(self):
        """Called when user presses SCAN — overlays indicator on live feed."""
        self._overlay = True
        self._pulse_on = True
        self._pulse_timer.start(500)
        self.setStyleSheet(f"""
            QLabel {{
                background-color: {C['surface']};
                border: 1px solid {C['accent']};
                border-radius: 10px;
            }}
        """)

    def show_result(self, annotated_path: str = None):
        """
        Freeze on the annotated result image from the pipeline.
        If no path given, shows a text confirmation instead.
        """
        self._overlay = False
        self._pulse_timer.stop()

        if annotated_path and os.path.exists(annotated_path):
            pixmap = QPixmap(annotated_path)
            self._frozen = True
            self.setText("")
            self.setPixmap(
                pixmap.scaled(self.size(), Qt.KeepAspectRatio,
                              Qt.SmoothTransformation)
            )
            self.setStyleSheet(f"""
                QLabel {{
                    background-color: {C['surface']};
                    border: 1px solid {C['green']};
                    border-radius: 10px;
                }}
            """)
        else:
            self.setStyleSheet(f"""
                QLabel {{
                    background-color: {C['surface']};
                    border: 1px solid {C['green']};
                    border-radius: 10px;
                    color: {C['green']};
                    font-family: 'JetBrains Mono', 'Consolas', monospace;
                    font-size: 14px;
                }}
            """)
            self.setText("✓  SCAN COMPLETE\n\nAnnotated image saved to logs/")

    def resume_live(self):
        """Unfreeze — go back to showing live camera feed."""
        self._frozen = False
        self.setStyleSheet(f"""
            QLabel {{
                background-color: {C['surface']};
                border: 1px solid {C['border']};
                border-radius: 10px;
            }}
        """)

    def get_last_frame(self):
        """Return the most recent camera frame (numpy BGR) for the pipeline."""
        return self._last_frame

    def _pulse(self):
        self._pulse_on = not self._pulse_on



class ScanWorker(QThread):
    """
    Runs the pipeline in a background thread so the UI stays responsive.
    Receives the already-captured frame from CameraView so the camera
    does NOT need to be opened again inside the pipeline.
    """
    finished      = Signal(list)    # list of verdict dicts
    error         = Signal(str)
    result_image  = Signal(str)     # path to annotated image

    def __init__(self, expected: list, frame, image_path: str = None):
        super().__init__()
        self.expected   = expected
        self.frame      = frame       # numpy BGR frame captured from CameraThread
        self.image_path = image_path  # optional — for loading a file instead

    def run(self):
        try:
            import sys, os, cv2, tempfile
            sys.path.insert(0, os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)
            )))
            from main import run_pipeline

            # If we have a live frame from the camera, save it to a temp file
            # so run_pipeline can load it via cv2.imread (cleanest integration)
            temp_path = None
            if self.frame is not None and self.image_path is None:
                tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
                temp_path = tmp.name
                tmp.close()
                cv2.imwrite(temp_path, self.frame)
                use_path = temp_path
            else:
                use_path = self.image_path

            results, out_path = run_pipeline(
                image_path  = use_path,
                show_window = False,
            )

            # Clean up temp file
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

            if results is None:
                self.error.emit("Pipeline returned no results — no frame captured.")
                return

            # Emit annotated image path so UI can display it
            if out_path:
                self.result_image.emit(out_path)

            # Match results against expected list
            expected_upper = {e.upper() for e in self.expected}
            found_upper    = {r["final_name"].upper() for r in results
                              if r["final_name"] not in ("UNKNOWN", "PENDING_REVIEW")}

            verdicts = []
            for r in results:
                name = r["final_name"].upper()
                if r["final_name"] == "PENDING_REVIEW":
                    scan_status = "PENDING_REVIEW"
                elif name in expected_upper:
                    scan_status = "MATCHED"
                else:
                    scan_status = "EXTRA"

                verdicts.append({
                    "box_id":      r["box_id"],
                    "final_name":  r["final_name"],
                    "confidence":  r["confidence"],
                    "layer4_note": r["layer4_note"],
                    "scan_status": scan_status,
                })

            # Mark expected medicines never found
            for exp_name in self.expected:
                if exp_name.upper() not in found_upper:
                    verdicts.append({
                        "box_id":      None,
                        "final_name":  exp_name,
                        "confidence":  "NONE",
                        "layer4_note": "❌ Not detected in scan",
                        "scan_status": "MISSING",
                    })

            self.finished.emit(verdicts)

        except Exception:
            import traceback
            self.error.emit(traceback.format_exc())


# ── Summary bar ───────────────────────────────────────────────────────────────

class SummaryBar(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setFixedHeight(64)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(20, 0, 20, 0)
        layout.setSpacing(32)

        self._cells = {}
        for key, label, colour in [
            ("matched",  "MATCHED",  C["green"]),
            ("missing",  "MISSING",  C["red"]),
            ("extra",    "EXTRA",    C["amber"]),
            ("review",   "REVIEW",   C["accent"]),
        ]:
            cell = QVBoxLayout()
            cell.setSpacing(2)
            num = QLabel("—")
            num.setStyleSheet(f"""
                color: {colour};
                font-family: 'JetBrains Mono', 'Consolas', monospace;
                font-size: 22px;
                font-weight: 700;
            """)
            num.setAlignment(Qt.AlignCenter)
            lbl = QLabel(label)
            lbl.setObjectName("section_title")
            lbl.setAlignment(Qt.AlignCenter)
            cell.addWidget(num)
            cell.addWidget(lbl)
            layout.addLayout(cell)
            self._cells[key] = num

        layout.addStretch()

        self.ts_lbl = QLabel("")
        self.ts_lbl.setObjectName("mono")
        self.ts_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        layout.addWidget(self.ts_lbl)

    def update(self, verdicts: list):
        counts = {"matched": 0, "missing": 0, "extra": 0, "review": 0}
        for v in verdicts:
            s = v.get("scan_status", "")
            if s == "MATCHED":        counts["matched"] += 1
            elif s == "MISSING":      counts["missing"] += 1
            elif s == "EXTRA":        counts["extra"]   += 1
            elif s == "PENDING_REVIEW": counts["review"] += 1

        for key, num_lbl in self._cells.items():
            num_lbl.setText(str(counts[key]))

        self.ts_lbl.setText(datetime.now().strftime("Last scan  %H:%M:%S"))


# ── Main window ───────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MedVerify — Medicine Verification System")
        self.setMinimumSize(1100, 700)
        self.resize(1280, 800)
        self._expected_rows: dict[str, ExpectedRow] = {}
        self._worker = None
        self._annotated_path = None
        self._build_ui()

        # ── Start live camera feed ─────────────────────────────────────────────
        # from config import CAM_INDEX, CAM_WIDTH, CAM_HEIGHT
        self._cam_thread = CameraThread(
            cam_index = 0,
            width     = 1920,
            height    = 1080,
        )
        self._cam_thread.frame_ready.connect(self.camera_view.update_frame)
        self._cam_thread.camera_error.connect(self._on_camera_error)
        self._cam_thread.start()

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # ── Top bar ───────────────────────────────────────────────────────────
        topbar = QFrame()
        topbar.setFixedHeight(52)
        topbar.setStyleSheet(f"""
            QFrame {{
                background-color: {C['surface']};
                border-bottom: 1px solid {C['border']};
            }}
        """)
        tb_layout = QHBoxLayout(topbar)
        tb_layout.setContentsMargins(24, 0, 24, 0)

        logo = QLabel("◈  MEDVERIFY")
        logo.setStyleSheet(f"""
            color: {C['text']};
            font-size: 14px;
            font-weight: 800;
            letter-spacing: 3px;
        """)

        self.status_dot = QLabel("●  READY")
        self.status_dot.setStyleSheet(f"""
            color: {C['text_dim']};
            font-family: 'JetBrains Mono', 'Consolas', monospace;
            font-size: 11px;
            letter-spacing: 1px;
        """)

        tb_layout.addWidget(logo)
        tb_layout.addStretch()
        tb_layout.addWidget(self.status_dot)
        root_layout.addWidget(topbar)

        # ── Body ──────────────────────────────────────────────────────────────
        body = QSplitter(Qt.Horizontal)
        body.setHandleWidth(1)
        body.setChildrenCollapsible(False)

        # ── LEFT PANEL — Expected medicines ───────────────────────────────────
        left = QWidget()
        left.setMinimumWidth(300)
        left.setMaximumWidth(400)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(20, 20, 10, 20)
        left_layout.setSpacing(14)

        exp_title = QLabel("EXPECTED MEDICINES")
        exp_title.setObjectName("section_title")

        sub = QLabel("List every medicine you expect to receive before scanning.")
        sub.setStyleSheet(f"color: {C['text_dim']}; font-size: 12px;")
        sub.setWordWrap(True)

        # Add input row
        add_row = QHBoxLayout()
        add_row.setSpacing(8)
        self.add_input = QLineEdit()
        self.add_input.setPlaceholderText("Medicine name…")
        self.add_input.returnPressed.connect(self._add_medicine)
        add_btn = QPushButton("ADD")
        add_btn.setObjectName("primary")
        add_btn.setFixedWidth(70)
        add_btn.clicked.connect(self._add_medicine)
        add_row.addWidget(self.add_input)
        add_row.addWidget(add_btn)

        # List container
        self.list_container = QVBoxLayout()
        self.list_container.setSpacing(4)
        self.list_container.setAlignment(Qt.AlignTop)

        list_scroll_widget = QWidget()
        list_scroll_widget.setLayout(self.list_container)

        scroll = QScrollArea()
        scroll.setWidget(list_scroll_widget)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        # Count label
        self.count_lbl = QLabel("0 medicines listed")
        self.count_lbl.setStyleSheet(f"color: {C['text_dim']}; font-size: 11px;")

        # Clear all
        clear_btn = QPushButton("Clear All")
        clear_btn.setObjectName("ghost")
        clear_btn.clicked.connect(self._clear_all)

        bottom_row = QHBoxLayout()
        bottom_row.addWidget(self.count_lbl)
        bottom_row.addStretch()
        bottom_row.addWidget(clear_btn)

        left_layout.addWidget(exp_title)
        left_layout.addWidget(sub)
        left_layout.addLayout(add_row)
        left_layout.addWidget(scroll, 1)
        left_layout.addLayout(bottom_row)

        # ── CENTRE PANEL — Camera + scan button ───────────────────────────────
        centre = QWidget()
        centre_layout = QVBoxLayout(centre)
        centre_layout.setContentsMargins(10, 20, 10, 20)
        centre_layout.setSpacing(14)

        cam_title = QLabel("CAMERA FEED")
        cam_title.setObjectName("section_title")

        self.camera_view = CameraView()
        self.camera_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # Scan button
        self.scan_btn = QPushButton("⬤  SCAN NOW")
        self.scan_btn.setObjectName("scan_btn")
        self.scan_btn.setFixedHeight(52)
        self.scan_btn.clicked.connect(self._start_scan)

        # Hint
        hint = QLabel("Position all medicine boxes within the camera frame, then press SCAN.")
        hint.setStyleSheet(f"color: {C['text_dim']}; font-size: 11px;")
        hint.setWordWrap(True)
        hint.setAlignment(Qt.AlignCenter)

        centre_layout.addWidget(cam_title)
        centre_layout.addWidget(self.camera_view, 1)
        centre_layout.addWidget(self.scan_btn)
        centre_layout.addWidget(hint)

        # ── RIGHT PANEL — Scan results ────────────────────────────────────────
        right = QWidget()
        right.setMinimumWidth(280)
        right.setMaximumWidth(420)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(10, 20, 20, 20)
        right_layout.setSpacing(14)

        res_title = QLabel("SCAN RESULTS")
        res_title.setObjectName("section_title")

        self.result_container = QVBoxLayout()
        self.result_container.setSpacing(6)
        self.result_container.setAlignment(Qt.AlignTop)

        self.result_placeholder = QLabel(
            "Results will appear here\nafter scanning."
        )
        self.result_placeholder.setStyleSheet(
            f"color: {C['text_dimmer']}; font-size: 12px;"
        )
        self.result_placeholder.setAlignment(Qt.AlignCenter)
        self.result_container.addWidget(self.result_placeholder)

        res_scroll_widget = QWidget()
        res_scroll_widget.setLayout(self.result_container)

        res_scroll = QScrollArea()
        res_scroll.setWidget(res_scroll_widget)
        res_scroll.setWidgetResizable(True)
        res_scroll.setFrameShape(QFrame.NoFrame)
        res_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        right_layout.addWidget(res_title)
        right_layout.addWidget(res_scroll, 1)

        # Summary bar (lives below the splitter)
        self.summary_bar = SummaryBar()

        body.addWidget(left)
        body.addWidget(centre)
        body.addWidget(right)
        body.setSizes([320, 600, 360])

        root_layout.addWidget(body, 1)
        root_layout.addWidget(self.summary_bar)

    # ── Logic ─────────────────────────────────────────────────────────────────

    def _add_medicine(self):
        name = self.add_input.text().strip().upper()
        if not name:
            return
        if name in self._expected_rows:
            self.add_input.clear()
            return

        row = ExpectedRow(name)
        row.removed.connect(self._remove_medicine)
        self._expected_rows[name] = row
        self.list_container.addWidget(row)
        self.add_input.clear()
        self._update_count()

    def _remove_medicine(self, name: str):
        row = self._expected_rows.pop(name, None)
        if row:
            self.list_container.removeWidget(row)
            row.deleteLater()
        self._update_count()

    def _clear_all(self):
        for name in list(self._expected_rows.keys()):
            self._remove_medicine(name)

    def _update_count(self):
        n = len(self._expected_rows)
        self.count_lbl.setText(f"{n} medicine{'s' if n != 1 else ''} listed")
        self.scan_btn.setEnabled(n > 0)
        if n == 0:
            self.scan_btn.setEnabled(False)

    def _start_scan(self):
        if not self._expected_rows:
            return

        # Clear old results — never delete the placeholder, just hide it
        for i in reversed(range(self.result_container.count())):
            w = self.result_container.itemAt(i).widget()
            if w and w is not self.result_placeholder:
                w.deleteLater()
        self.result_placeholder.hide()

        # Reset row badges
        for row in self._expected_rows.values():
            row.set_status("SCANNING")

        # Update UI state
        self.scan_btn.setEnabled(False)
        self.scan_btn.setText("SCANNING…")
        self.status_dot.setText("●  SCANNING")
        self.status_dot.setStyleSheet(f"""
            color: {C['accent']};
            font-family: 'JetBrains Mono', 'Consolas', monospace;
            font-size: 11px;
            letter-spacing: 1px;
        """)

        # Grab the current frame from the live feed
        current_frame = self.camera_view.get_last_frame()
        self.camera_view.start_scan()

        # Launch worker with the captured frame — no manual snapshot needed
        expected_list = list(self._expected_rows.keys())
        self._worker = ScanWorker(expected_list, frame=current_frame)
        self._worker.finished.connect(self._on_scan_done)
        self._worker.error.connect(self._on_scan_error)
        self._worker.result_image.connect(self._on_result_image)
        self._worker.start()

    def _on_result_image(self, path: str):
        """Called as soon as the annotated image is saved — freeze camera view on it."""
        self._annotated_path = path
        self.camera_view.show_result(path)

    def _on_scan_done(self, verdicts: list):
        # If result_image wasn't emitted (no annotated file), show text fallback
        if not self._annotated_path:
            self.camera_view.show_result()

        self.scan_btn.setEnabled(True)
        self.scan_btn.setText("⬤  SCAN AGAIN")
        self.status_dot.setText("●  READY")
        self.status_dot.setStyleSheet(f"""
            color: {C['green']};
            font-family: 'JetBrains Mono', 'Consolas', monospace;
            font-size: 11px;
            letter-spacing: 1px;
        """)

        # Resume live feed after 4 seconds so user can see the annotated result
        QTimer.singleShot(4000, self._resume_camera)

        # Build lookup from scan results
        found: dict[str, dict] = {}
        for v in verdicts:
            found[v["final_name"].upper()] = v

        # Update expected rows
        for name, row in self._expected_rows.items():
            if name in found:
                status = found[name].get("scan_status", "MATCHED")
                row.set_status(status)
            else:
                row.set_status("MISSING")

        # Populate results panel
        for v in verdicts:
            res_row = ResultRow(
                box_id      = v["box_id"],
                found_name  = v["final_name"],
                confidence  = v["confidence"],
                layer4_note = v["layer4_note"],
            )
            self.result_container.addWidget(res_row)

        # Update summary bar
        all_verdicts = list(verdicts)
        for name in self._expected_rows:
            if name.upper() not in found:
                all_verdicts.append({
                    "scan_status": "MISSING",
                    "final_name":  name,
                })
        self.summary_bar.update(all_verdicts)

    def _resume_camera(self):
        """Unfreeze camera view and resume live feed after showing result."""
        self._annotated_path = None
        self.camera_view.resume_live()

    def _on_camera_error(self, msg: str):
        self.camera_view.setText(f"Camera error:\n{msg}")
        self.camera_view.setStyleSheet(f"""
            QLabel {{
                background-color: {C['surface']};
                border: 1px solid {C['red']};
                border-radius: 10px;
                color: {C['red']};
                font-size: 12px;
            }}
        """)

    def _on_scan_error(self, msg: str):
        self.scan_btn.setEnabled(True)
        self.scan_btn.setText("⬤  SCAN NOW")
        self.status_dot.setText("●  ERROR")
        self.status_dot.setStyleSheet(f"""
            color: {C['red']};
            font-family: 'JetBrains Mono', 'Consolas', monospace;
            font-size: 11px;
        """)
        err = QLabel(f"Pipeline error:\n{msg}")
        err.setStyleSheet(f"color: {C['red']}; font-size: 12px;")
        err.setWordWrap(True)
        self.result_container.addWidget(err)
        self.camera_view.resume_live()

    def closeEvent(self, event):
        """Stop camera thread cleanly when window is closed."""
        self._cam_thread.stop()
        event.accept()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLESHEET)

    # Try to load DM Sans — falls back to system sans-serif gracefully
    QFontDatabase.addApplicationFont("data/DMSans-Regular.ttf")
    QFontDatabase.addApplicationFont("data/JetBrainsMono-Regular.ttf")

    window = MainWindow()
    window.show()
    sys.exit(app.exec())