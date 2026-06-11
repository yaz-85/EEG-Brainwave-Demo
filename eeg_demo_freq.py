import sys
import os
import time
import numpy as np
from collections import deque

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QStackedWidget, QSizePolicy, QFrame, QGraphicsOpacityEffect
)
from PyQt6.QtCore import (
    Qt, QTimer, QThread, pyqtSignal, QObject, QPropertyAnimation,
    QEasingCurve, QSequentialAnimationGroup, QParallelAnimationGroup
)
from PyQt6.QtGui import QFont, QFontDatabase, QColor, QPalette, QPixmap, QPainter, QLinearGradient

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from scipy.signal import welch, butter, filtfilt, iirnotch
from scipy.integrate import trapezoid as _trapz

BG_COLOR        = "#050331"
PINK            = "#c71884"
BLUE_BTN        = "#142787"
WHITE           = "#ffffff"
TEXT_DIM        = "#8888bb"

BAND_COLORS = {
    "alfa":  "#c71884",
    "beta":  "#6018c7",
    "gamma": "#1888c7",
    "delta": "#c79118",
    "theta": "#18c744",
}

FS              = 256
WINDOW_SIZE     = 512
STEP_SIZE       = 32
BUFFER_SECONDS  = 8      
RAW_BUFFER      = FS * BUFFER_SECONDS

BANDS = {
    "delta": (1,   4),
    "theta": (4,   8),
    "alfa":  (8,  12),
    "beta":  (12, 30),
    "gamma": (30, 45),
}

class EEGWorker(QObject):
    new_sample   = pyqtSignal(float, float)   # AF7, AF8
    stream_ready = pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self._running = False

    def start_stream(self):
        try:
            from pylsl import StreamInlet, resolve_byprop
            streams = resolve_byprop('type', 'EEG', timeout=5.0)
            if not streams:
                self.stream_ready.emit(False)
                return
            self.inlet = StreamInlet(streams[0])
            self.stream_ready.emit(True)
            self._running = True
            self._loop()
        except Exception as e:
            print(f"[EEGWorker] Error: {e}")
            self.stream_ready.emit(False)

    def _loop(self):
        while self._running:
            sample, _ = self.inlet.pull_sample(timeout=0.02)
            if sample is not None:
                self.new_sample.emit(float(sample[1]), float(sample[2]))

    def stop(self):
        self._running = False


class EEGThread(QThread):
    new_sample   = pyqtSignal(float, float)
    stream_ready = pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self.worker = EEGWorker()
        self.worker.new_sample.connect(self.new_sample)
        self.worker.stream_ready.connect(self.stream_ready)

    def run(self):
        self.worker.start_stream()

    def stop(self):
        self.worker.stop()
        self.quit()
        self.wait()

from scipy.signal import detrend as _detrend

def _bandpass_filter(data, lowcut, highcut, fs, order=4):
    if len(data) < 100:
        return data
    nyquist = 0.5 * fs
    high = min(0.99, highcut / nyquist)
    low  = max(0.01, lowcut  / nyquist)
    if low >= high:
        return data
    try:
        b, a = butter(order, [low, high], btype='band')
        padlen = min(3 * max(len(b), len(a)), len(data) - 1)
        return filtfilt(b, a, data, padlen=padlen)
    except Exception:
        return data

def _notch_filter(data, freq, fs, Q=30):
    if len(data) < 100 or freq >= fs / 2:
        return data
    nyquist = 0.5 * fs
    try:
        b, a = iirnotch(freq / nyquist, Q)
        padlen = min(3 * max(len(b), len(a)), len(data) - 1)
        return filtfilt(b, a, data, padlen=padlen)
    except Exception:
        return data

def preprocess(data: np.ndarray) -> np.ndarray | None:
    if len(data) < 100:
        return None
    try:
        x = _detrend(data, type='linear')
        x = _notch_filter(x, freq=60, fs=FS)
        x = _bandpass_filter(x, lowcut=0.5, highcut=45.0, fs=FS)
        std = np.std(x)
        if std < 1e-10:
            return None
        x = (x - np.mean(x)) / std

        return x
    except Exception:
        return None


def compute_bandpower(data: np.ndarray, fs: int, band: tuple) -> float:
    if data is None or len(data) < 256:
        return 0.0
    nperseg = min(512, len(data) // 2)
    if nperseg < 256:
        return 0.0
    freqs, psd = welch(data, fs, nperseg=nperseg, window='hann', scaling='density')
    idx = np.logical_and(freqs >= band[0], freqs <= band[1])
    if not np.any(idx):
        return 0.0
    return float(_trapz(psd[idx], freqs[idx]))

EMA_ALPHA = 0.3

class StyledButton(QPushButton):
    def __init__(self, text, parent=None, font_body=None):
        super().__init__(text, parent)
        self.setStyleSheet(f"""
            QPushButton {{
                background-color: {BLUE_BTN};
                color: {WHITE};
                border: none;
                border-radius: 10px;
                padding: 14px 48px;
                font-size: 18px;
            }}
            QPushButton:hover {{
                background-color: #1e3aaa;
            }}
            QPushButton:pressed {{
                background-color: #0f1f66;
            }}
            QPushButton:disabled {{
                background-color: #2a2a55;
                color: #666688;
            }}
        """)
        if font_body:
            self.setFont(font_body)
        self.setCursor(Qt.CursorShape.PointingHandCursor)


class InstructionLabel(QLabel):
    def __init__(self, text="", parent=None, font_body=None):
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setStyleSheet(f"""
            color: {WHITE};
            font-size: 20px;
            background: transparent;
            padding: 10px 30px;
            line-height: 1.5;
        """)
        if font_body:
            self.setFont(font_body)


class StatusBadge(QLabel):
    def __init__(self, parent=None, font_body=None):
        super().__init__("", parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if font_body:
            self.setFont(font_body)

    def set_status(self, connected: bool):
        if connected:
            self.setText("● Muse conectada")
            self.setStyleSheet(f"color: #18c744; font-size:15px; background:transparent;")
        else:
            self.setText("○ Sin conexión LSL — revisa BlueMuse")
            self.setStyleSheet(f"color: #c79118; font-size:15px; background:transparent;")

class RawEEGCanvas(FigureCanvas):
    def __init__(self):
        self.fig = Figure(figsize=(10, 3), facecolor=BG_COLOR)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111)
        self._style_axes()
        self.buf_left  = deque(maxlen=RAW_BUFFER)
        self.buf_right = deque(maxlen=RAW_BUFFER)
        self._init_lines()
        self.fig.tight_layout(pad=1.5)

    def _style_axes(self):
        self.ax.set_facecolor(BG_COLOR)
        self.ax.tick_params(colors=TEXT_DIM, labelsize=9)
        for spine in self.ax.spines.values():
            spine.set_edgecolor("#1a1a4a")
        self.ax.set_xlabel("Tiempo (s)", color=TEXT_DIM, fontsize=10)
        self.ax.set_ylabel("Amplitud (µV)", color=TEXT_DIM, fontsize=10)
        self.ax.set_title("Señal EEG cruda — AF7 (izq.) / AF8 (der.)", color=WHITE, fontsize=11)
        self.ax.set_xlim(0, BUFFER_SECONDS)
        self.ax.set_ylim(-200, 200)

    def _init_lines(self):
        t = np.linspace(0, BUFFER_SECONDS, RAW_BUFFER)
        self.line_left,  = self.ax.plot(t, np.zeros(RAW_BUFFER),
                                         color=WHITE, lw=1.0, alpha=0.85, label="AF7")
        self.line_right, = self.ax.plot(t, np.zeros(RAW_BUFFER),
                                         color="#aaaaff", lw=1.0, alpha=0.6, label="AF8")
        self.ax.legend(loc="upper right", facecolor=BG_COLOR,
                       edgecolor="#1a1a4a", labelcolor=WHITE, fontsize=9)

    def add_sample(self, left, right):
        self.buf_left.append(left)
        self.buf_right.append(right)

    def refresh(self):
        n = RAW_BUFFER
        left  = list(self.buf_left)
        right = list(self.buf_right)
        left  = [0.0] * (n - len(left))  + left
        right = [0.0] * (n - len(right)) + right
        t = np.linspace(0, BUFFER_SECONDS, n)
        self.line_left.set_data(t,  left)
        self.line_right.set_data(t, right)
        all_vals = left + right
        if any(v != 0 for v in all_vals):
            mn, mx = min(all_vals), max(all_vals)
            pad = max(50, (mx - mn) * 0.2)
            self.ax.set_ylim(mn - pad, mx + pad)
        self.draw_idle()


class BandPowerCanvas(FigureCanvas):
    POWER_HISTORY = 200   

    def __init__(self):
        self.fig = Figure(figsize=(10, 4), facecolor=BG_COLOR)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111)
        self._style_axes()
        self.histories = {b: deque(maxlen=self.POWER_HISTORY) for b in BANDS}
        self.lines = {}
        self._init_lines()
        self.fig.tight_layout(pad=1.5)

    def _style_axes(self):
        self.ax.set_facecolor(BG_COLOR)
        self.ax.tick_params(colors=TEXT_DIM, labelsize=9)
        for spine in self.ax.spines.values():
            spine.set_edgecolor("#1a1a4a")
        self.ax.set_xlabel("Tiempo (frames)", color=TEXT_DIM, fontsize=10)
        self.ax.set_ylabel("Potencia relativa (fracción)", color=TEXT_DIM, fontsize=10)
        self.ax.set_title("Potencia de bandas cerebrales en tiempo real", color=WHITE, fontsize=11)
        self.ax.set_xlim(0, self.POWER_HISTORY)
        self.ax.set_ylim(0, 1.0)

    def _init_lines(self):
        for band, color in BAND_COLORS.items():
            y = np.zeros(self.POWER_HISTORY)
            line, = self.ax.plot(y, color=color, lw=1.8, label=band.capitalize())
            self.lines[band] = line
        self.ax.legend(
            loc="upper right", facecolor=BG_COLOR,
            edgecolor="#1a1a4a", labelcolor=WHITE, fontsize=10,
            framealpha=0.8
        )

    def add_powers(self, powers: dict):
        for band, val in powers.items():
            self.histories[band].append(float(np.clip(val, 0.0, 1.0)))

    def refresh(self):
        n = self.POWER_HISTORY
        for band, line in self.lines.items():
            h = list(self.histories[band])
            h = [0.0] * (n - len(h)) + h
            line.set_ydata(h)
            line.set_xdata(range(n))
        vals = [v for hist in self.histories.values() for v in hist if v > 0]
        if vals:
            self.ax.set_ylim(0, min(1.0, max(vals) * 1.15))
        self.draw_idle()


class BasePage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"background-color: {BG_COLOR};")


class WelcomePage(BasePage):
    go_next = pyqtSignal()

    def __init__(self, font_title, font_body, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(30)
        layout.setContentsMargins(80, 60, 80, 60)

        title = QLabel("Tipos de ondas cerebrales")
        title.setFont(font_title)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(f"color: {PINK}; background:transparent; font-size:84px;")
        layout.addWidget(title)

        sub = QLabel("Una exploración interactiva de tu actividad cerebral en tiempo real")
        sub.setFont(font_body)
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setWordWrap(True)
        sub.setStyleSheet(f"color: {TEXT_DIM}; background:transparent; font-size:25px;")
        layout.addWidget(sub)

        layout.addSpacing(20)

        btn = StyledButton("Iniciar demo", font_body=font_body)
        btn.setFixedWidth(220)
        btn.clicked.connect(self.go_next)
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        btn_layout.addWidget(btn)
        btn_layout.addStretch()
        layout.addLayout(btn_layout)


class ConnectingPage(BasePage):
    connected    = pyqtSignal()
    connect_fail = pyqtSignal()

    def __init__(self, font_title, font_body, eeg_thread, parent=None):
        super().__init__(parent)
        self.eeg_thread = eeg_thread
        self.font_body  = font_body

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(24)
        layout.setContentsMargins(80, 80, 80, 80)

        self.label = QLabel("Bienvenido/a a la demostración de\nondas cerebrales con tu Muse 2")
        self.label.setFont(font_title)
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setWordWrap(True)
        self.label.setStyleSheet(f"color:{PINK}; background:transparent; font-size:50px;")
        layout.addWidget(self.label)

        self.desc = QLabel(
            "En los próximos minutos explorarás en tiempo real cómo tu cerebro\n"
            "genera distintos tipos de ondas según lo que haces o piensas.\n\n"
            "Asegúrate de que tu diadema Muse 2 esté encendida y conectada\n"
            "vía Bluetooth a través de BlueMuse antes de continuar."
        )
        self.desc.setFont(font_body)
        self.desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.desc.setWordWrap(True)
        self.desc.setStyleSheet(f"color:{WHITE}; background:transparent; font-size:18px; line-height:1.6;")
        layout.addWidget(self.desc)

        layout.addSpacing(10)

        self.status = StatusBadge(font_body=font_body)
        self.status.set_status(False)
        layout.addWidget(self.status)

        layout.addSpacing(16)

        self.btn = StyledButton("Buscar Muse →", font_body=font_body)
        self.btn.setFixedWidth(240)
        self.btn.clicked.connect(self._try_connect)
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_row.addWidget(self.btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.eeg_thread.stream_ready.connect(self._on_stream_ready)

    def _try_connect(self):
        self.btn.setEnabled(False)
        self.btn.setText("Buscando…")
        self.status.setText("Buscando stream EEG (5 s)…")
        self.status.setStyleSheet(f"color:{TEXT_DIM}; font-size:15px; background:transparent;")
        if not self.eeg_thread.isRunning():
            self.eeg_thread.start()

    def _on_stream_ready(self, ok):
        if ok:
            self.status.set_status(True)
            self.btn.setText("Conectado ✓")
            QTimer.singleShot(1500, self.connected)
        else:
            self.status.set_status(False)
            self.btn.setText("Reintentar")
            self.btn.setEnabled(True)


class RawSignalPage(BasePage):
    go_next = pyqtSignal()

    ARTIFACTS = [
        ("👁  Parpadea varias veces rápido", "parpadeo",
         "¡Bien! Deberías ver picos grandes — esos son artefactos de movimiento ocular."),
        ("😬  Aprieta los dientes brevemente", "dientes",
         "¡Perfecto! Esas oscilaciones de alta frecuencia son artefactos musculares (EMG)."),
    ]

    def __init__(self, font_title, font_body, parent=None):
        super().__init__(parent)
        self.font_body   = font_body
        self.artifact_idx = 0
        self._state = "waiting"

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(40, 24, 40, 24)

        hdr = QLabel("Señal EEG en bruto")
        hdr.setFont(font_title)
        hdr.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hdr.setStyleSheet(f"color:{PINK}; background:transparent; font-size:40px;")
        layout.addWidget(hdr)

        desc = QLabel(
            "Esta es tu señal eléctrica cerebral sin ningún filtro. "
            "El eje Y muestra la amplitud en microvoltios (µV)."
        )
        desc.setFont(font_body)
        desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        desc.setWordWrap(True)
        desc.setStyleSheet(f"color:{TEXT_DIM}; background:transparent; font-size:15px;")
        layout.addWidget(desc)

        self.canvas = RawEEGCanvas()
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.canvas)

        self.instr_label = InstructionLabel(font_body=font_body)
        self.instr_label.setStyleSheet(
            f"color:{WHITE}; font-size:20px; background:#0b0950; "
            f"border-radius:12px; padding:14px 30px;"
        )
        layout.addWidget(self.instr_label)

        self.feedback_label = QLabel("")
        self.feedback_label.setFont(font_body)
        self.feedback_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.feedback_label.setWordWrap(True)
        self.feedback_label.setStyleSheet(f"color:#18c744; background:transparent; font-size:16px;")
        layout.addWidget(self.feedback_label)

        self.btn = StyledButton("Ver en la señal →", font_body=font_body)
        self.btn.setFixedWidth(260)
        self.btn.clicked.connect(self._next_artifact)
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_row.addWidget(self.btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.timer = QTimer()
        self.timer.timeout.connect(self.canvas.refresh)
        self.timer.setInterval(80)

        self._show_artifact_step()

    def _show_artifact_step(self):
        instr, _, _ = self.ARTIFACTS[self.artifact_idx]
        self.instr_label.setText(instr)
        self.feedback_label.setText("")
        self.btn.setText("Ya lo hice →")
        self._state = "waiting"

    def _next_artifact(self):
        if self._state == "waiting":
            _, _, feedback = self.ARTIFACTS[self.artifact_idx]
            self.feedback_label.setText(feedback)
            self.btn.setText("Continuar →")
            self._state = "feedback"

        elif self._state == "feedback":
            self.artifact_idx += 1
            if self.artifact_idx < len(self.ARTIFACTS):
                self._show_artifact_step()
            else:
                self.instr_label.setText(
                    "✅  ¡Excelente! Ya conoces los dos artefactos más comunes.\n"
                    "Pulsa Siguiente para explorar las bandas cerebrales."
                )
                self.feedback_label.setText("")
                self.btn.setText("Siguiente →")
                self._state = "done"

        elif self._state == "done":
            self.timer.stop()
            self.go_next.emit()

    def add_sample(self, left, right):
        self.canvas.add_sample(left, right)

    def activate(self):
        self.artifact_idx = 0
        self._state = "waiting"
        self._show_artifact_step()
        self.timer.start()

    def deactivate(self):
        self.timer.stop()


class BandExplainPage(BasePage):
    go_next = pyqtSignal()

    STEPS = [
        {
            "title":   "Ondas Delta (1–4 Hz)",
            "instr":   "🌙  Las ondas delta se registra durante periodos de muy baja actividad cerebral y sueño profundo.\n"
                       "Las ondas delta son altísimas en bebés y niños. A medida que envejecemos, estas ondas disminuyen.",
            "band":    "delta",
            "expect":  "En los adultos mayores de 45 años, el sueño profundo se vuelve más ligero y la actividad delta decae notablemente."
        },
        {
            "title":   "Ondas Theta (4–8 Hz)",
            "instr":   "🧘  La actividad theta se registra durante periodos de baja actividad cerebral, sueño o somnolencia.\n"
                       "Estas ondas se asocian con estados de sueño ligero o meditación.",
            "band":    "theta",
            "expect":  "Dominan la fase inicial del sueño y el sueño REM, donde se forman los sueños y se consolidan los recuerdos."
        },
        {
            "title":   "Ondas Alfa (8–12 Hz)",
            "instr":   "😌  Cierra los ojos, respira profundo y relájate completamente. "
                       "Mantente tranquilo/a unos segundos.\n"
                       "Las ondas alfa dominan cuando descansamos con ojos cerrados.",
            "band":    "alfa",
            "expect":  "La línea rosa (Alfa) es la más fácil de ver: debería subir claramente "
                       "cuando cierras los ojos y te relajas."
        },
        {
            "title":   "Ondas Beta (12–30 Hz)",
            "instr":   "🧮  Resuelve mentalmente: ¿cuánto es 17 × 8?\n"
                       "Intenta concentrarte en el cálculo sin distracciones.\n"
                       "Las ondas beta aumentan durante el pensamiento activo, atención focalizada, y resolución de problemas.",
            "band":    "beta",
            "expect":  "La línea morada (Beta) debería aumentar mientras te concentras."
        },
        {
            "title":   "Ondas Gamma (30–45 Hz)",
            "instr":   "⚡  Imagina vívidamente un lugar que te guste mucho: "
                       "los colores, sonidos y sensaciones de ese lugar.\n"
                       "Las ondas gamma se asocian a integración cognitiva de alto nivel.",
            "band":    "gamma",
            "expect":  "La línea azul (Gamma) es la más difícil de modular conscientemente, "
                       "pero puede subir durante imaginería mental intensa."
        },
    ]

    def __init__(self, font_title, font_body, parent=None):
        super().__init__(parent)
        self.font_body  = font_body
        self.step_idx   = 0

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(40, 20, 40, 20)

        self.hdr = QLabel("Potencia de bandas cerebrales")
        self.hdr.setFont(font_title)
        self.hdr.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hdr.setStyleSheet(f"color:{PINK}; background:transparent; font-size:40px;")
        layout.addWidget(self.hdr)

        self.canvas = BandPowerCanvas()
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.canvas)

        self.step_label = QLabel("")
        self.step_label.setFont(font_body)
        self.step_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.step_label.setStyleSheet(f"color:{TEXT_DIM}; font-size:13px; background:transparent;")
        layout.addWidget(self.step_label)

        instr_frame = QWidget()
        instr_frame.setStyleSheet("background:#0b0950; border-radius:14px;")
        instr_layout = QVBoxLayout(instr_frame)
        instr_layout.setContentsMargins(20, 14, 20, 14)
        instr_layout.setSpacing(6)

        self.band_badge = QLabel("")
        self.band_badge.setFont(font_body)
        self.band_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.band_badge.setStyleSheet(f"font-size:15px; font-weight:bold; background:transparent;")
        instr_layout.addWidget(self.band_badge)

        self.instr_label = QLabel("")
        self.instr_label.setFont(font_body)
        self.instr_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.instr_label.setWordWrap(True)
        self.instr_label.setStyleSheet(f"color:{WHITE}; font-size:18px; background:transparent;")
        instr_layout.addWidget(self.instr_label)

        self.expect_label = QLabel("")
        self.expect_label.setFont(font_body)
        self.expect_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.expect_label.setWordWrap(True)
        self.expect_label.setStyleSheet(f"color:{TEXT_DIM}; font-size:14px; background:transparent;")
        instr_layout.addWidget(self.expect_label)

        layout.addWidget(instr_frame)

        self.btn = StyledButton("Siguiente →", font_body=font_body)
        self.btn.setFixedWidth(220)
        self.btn.clicked.connect(self._next_step)
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_row.addWidget(self.btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.timer = QTimer()
        self.timer.timeout.connect(self.canvas.refresh)
        self.timer.setInterval(100)

        self._buf_left  = deque(maxlen=WINDOW_SIZE)
        self._buf_right = deque(maxlen=WINDOW_SIZE)
        self._sample_count = 0
        self._ema = {band: 0.0 for band in BANDS}

    def _show_step(self):
        step = self.STEPS[self.step_idx]
        band = step["band"]
        color = BAND_COLORS[band]
        self.hdr.setText(f"Banda activa: {step['title']}")
        self.band_badge.setText(f"— {band.upper()} —")
        self.band_badge.setStyleSheet(
            f"color:{color}; font-size:35px; font-weight:bold; "
            f"background:transparent; letter-spacing:3px;"
        )
        self.instr_label.setText(step["instr"])
        self.expect_label.setText(f"💡 {step['expect']}")
        self.step_label.setText(f"Paso {self.step_idx + 1} / {len(self.STEPS)}")
        if self.step_idx == len(self.STEPS) - 1:
            self.btn.setText("Finalizar →")
        else:
            self.btn.setText("Siguiente →")

    def _next_step(self):
        self.step_idx += 1
        if self.step_idx >= len(self.STEPS):
            self.timer.stop()
            self.go_next.emit()
        else:
            self._show_step()

    def add_sample(self, left, right):
        self._buf_left.append(left)
        self._buf_right.append(right)
        self._sample_count += 1
        if self._sample_count >= STEP_SIZE:
            self._sample_count = 0
            self._compute_and_push()

    def _compute_and_push(self):
        data_l = np.array(self._buf_left)
        data_r = np.array(self._buf_right)

        clean_l = preprocess(data_l)
        clean_r = preprocess(data_r)

        if clean_l is None or clean_r is None:
            return

        abs_powers_l = {band: compute_bandpower(clean_l, FS, rng) for band, rng in BANDS.items()}
        abs_powers_r = {band: compute_bandpower(clean_r, FS, rng) for band, rng in BANDS.items()}

        abs_avg = {band: (abs_powers_l[band] + abs_powers_r[band]) / 2.0 for band in BANDS}

        total = sum(abs_avg.values()) + 1e-12
        rel_powers = {band: val / total for band, val in abs_avg.items()}

        for band in BANDS:
            self._ema[band] = EMA_ALPHA * rel_powers[band] + (1.0 - EMA_ALPHA) * self._ema[band]

        self.canvas.add_powers(dict(self._ema))

    def activate(self):
        self.step_idx = 0
        self._ema = {band: 0.0 for band in BANDS} 
        self._show_step()
        self.timer.start()

    def deactivate(self):
        self.timer.stop()


class GoodbyePage(BasePage):
    def __init__(self, font_title, font_body, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(28)
        layout.setContentsMargins(80, 80, 80, 80)

        title = QLabel("¡Demostración completada!")
        title.setFont(font_title)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(f"color:{PINK}; background:transparent; font-size:46px;")
        layout.addWidget(title)

        summary_text = (
            "En esta sesión exploraste las cinco bandas de frecuencia cerebral:\n\n"
            "🟠  Delta (1–4 Hz)  — sueño profundo y recuperación\n"
            "🟢  Theta (4–8 Hz)  — meditación, creatividad y somnolencia\n"
            "🩷  Alfa  (8–12 Hz) — relajación consciente, ojos cerrados\n"
            "🟣  Beta (12–30 Hz) — concentración, pensamiento activo\n"
            "🔵  Gamma (30–45 Hz)— procesamiento de alto nivel, imaginería\n\n"
            "No te preocupes si no notaste los cambios esperados — aprender a modular tu propia\n"
            "actividad cerebral de forma consciente es toda una disciplina científica llamada neurofeedback,\n"
            "¡y los expertos tardan semanas en dominarla!"
        )
        summary = QLabel(summary_text)
        summary.setFont(font_body)
        summary.setAlignment(Qt.AlignmentFlag.AlignCenter)
        summary.setWordWrap(True)
        summary.setStyleSheet(
            f"color:{WHITE}; background:#0b0950; border-radius:16px; "
            f"font-size:17px; padding:24px 36px; line-height:1.8;"
        )
        layout.addWidget(summary)

        farewell = QLabel(
            "Tu cerebro es extraordinario, cada pensamiento,\n"
            "emoción y acción deja una huella eléctrica en tiempo real."
        )
        farewell.setFont(font_body)
        farewell.setAlignment(Qt.AlignmentFlag.AlignCenter)
        farewell.setWordWrap(True)
        farewell.setStyleSheet(f"color:{TEXT_DIM}; background:transparent; font-size:16px;")
        layout.addWidget(farewell)

        btn = StyledButton("Cerrar", font_body=font_body)
        btn.setFixedWidth(180)
        btn.clicked.connect(QApplication.instance().quit)
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_row.addWidget(btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("EEG Brainwave Demo — Muse 2")
        self.resize(1200, 760)
        self.setStyleSheet(f"background-color:{BG_COLOR};")

        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.font_title = self._load_font(
            os.path.join(base_dir, "HelloChristmas-1Ge70.ttf"), 40
        )
        self.font_body = self._load_font(
            os.path.join(base_dir, "Timeburner-xJB8.ttf"), 16
        )

        self.eeg_thread = EEGThread()
        self.eeg_thread.new_sample.connect(self._dispatch_sample)

        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)

        self.page_welcome    = WelcomePage(self.font_title, self.font_body)
        self.page_connecting = ConnectingPage(self.font_title, self.font_body, self.eeg_thread)
        self.page_raw        = RawSignalPage(self.font_title, self.font_body)
        self.page_bands      = BandExplainPage(self.font_title, self.font_body)
        self.page_goodbye    = GoodbyePage(self.font_title, self.font_body)

        for page in [self.page_welcome, self.page_connecting,
                     self.page_raw, self.page_bands, self.page_goodbye]:
            self.stack.addWidget(page)

        self.page_welcome.go_next.connect(lambda: self._go_to(1))
        self.page_connecting.connected.connect(lambda: self._go_to(2))
        self.page_raw.go_next.connect(lambda: self._go_to(3))
        self.page_bands.go_next.connect(lambda: self._go_to(4))

        self.stack.setCurrentIndex(0)

    def _load_font(self, path, size):
        fid = QFontDatabase.addApplicationFont(path)
        if fid >= 0:
            family = QFontDatabase.applicationFontFamilies(fid)[0]
            f = QFont(family, size)
        else:
            print(f"[WARN] No se pudo cargar la fuente: {path}")
            f = QFont("Arial", size)
        return f

    def _go_to(self, idx):
        current = self.stack.currentWidget()
        if hasattr(current, "deactivate"):
            current.deactivate()

        self.stack.setCurrentIndex(idx)
        new_page = self.stack.currentWidget()
        if hasattr(new_page, "activate"):
            new_page.activate()

    def _dispatch_sample(self, left, right):
        idx = self.stack.currentIndex()
        if idx == 2:
            self.page_raw.add_sample(left, right)
        elif idx == 3:
            self.page_bands.add_sample(left, right)

    def closeEvent(self, event):
        self.eeg_thread.stop()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window,          QColor(BG_COLOR))
    palette.setColor(QPalette.ColorRole.WindowText,      QColor(WHITE))
    palette.setColor(QPalette.ColorRole.Base,            QColor(BG_COLOR))
    palette.setColor(QPalette.ColorRole.AlternateBase,   QColor("#0a0850"))
    palette.setColor(QPalette.ColorRole.Text,            QColor(WHITE))
    palette.setColor(QPalette.ColorRole.ButtonText,      QColor(WHITE))
    palette.setColor(QPalette.ColorRole.Highlight,       QColor(PINK))
    app.setPalette(palette)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())