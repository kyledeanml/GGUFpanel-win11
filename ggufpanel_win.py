#!/usr/bin/env python3
"""
GGUFpanel for Windows 11 — Native PySide6 Desktop Application
A hardware-accelerated GGUF model inspector, parameter tuner, local LLM studio,
and GGUF Text-to-Image studio styled with a dark neon (#0b0f19) aesthetic.
"""

import ctypes
import html
import logging
import os
import queue
import re
import shutil
import stat
import sys
import tempfile
import threading
import urllib.parse
import urllib.request
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import QObject, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QIcon,
    QKeySequence,
    QPainter,
    QPixmap,
    QShortcut,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTextBrowser,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from gguf_context import ContextAttachment, ContextFileLoader, SUPPORTED_CONTEXT_CATEGORIES
from gguf_engine import GGUFEngine
from gguf_image_profiles import (
    COMPONENT_LABELS,
    IMAGE_PROFILES,
    RECOMMENDED_T2I_MODELS,
    auto_discover_components,
)
from gguf_parser import GGUFReader, SUPPORTED_MODEL_EXTENSIONS


def resource_path(rel_path: str) -> str:
    """Resolve bundled resource path both in source tree and PyInstaller onefile/onedir."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    cand = os.path.join(base, rel_path)
    if os.path.exists(cand):
        return cand
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), rel_path)


def apply_windows11_dark_titlebar(hwnd: int):
    """Enable native Windows 11 dark titlebar & rounded corners via DWM."""
    if sys.platform != "win32" or not hwnd:
        return
    try:
        dwmapi = ctypes.windll.dwmapi
        DWMWA_USE_IMMERSIVE_DARK_MODE = 20
        val = ctypes.c_int(1)
        dwmapi.DwmSetWindowAttribute(
            ctypes.c_void_p(hwnd),
            DWMWA_USE_IMMERSIVE_DARK_MODE,
            ctypes.byref(val),
            ctypes.sizeof(val),
        )
        # DWMWA_CAPTION_COLOR = 35 (Windows 11 22H2+): match #0b0f19 -> BGR 0x00190F0B
        DWMWA_CAPTION_COLOR = 35
        caption_bgr = ctypes.c_int(0x00190F0B)
        dwmapi.DwmSetWindowAttribute(
            ctypes.c_void_p(hwnd),
            DWMWA_CAPTION_COLOR,
            ctypes.byref(caption_bgr),
            ctypes.sizeof(caption_bgr),
        )
    except Exception:
        pass


def _setup_logger() -> logging.Logger:
    logger = logging.getLogger("ggufpanel")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    try:
        log_dir = os.path.join(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir(), "GGUFpanel")
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(log_dir, "ggufpanel.log"), mode="w", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(fh)
    except Exception:
        logger.addHandler(logging.NullHandler())
    return logger


_LOG = _setup_logger()


def _markdown_inline_to_html(text: str) -> str:
    """Safely render **bold**, `code`, and newlines as rich HTML without raw HTML injection."""
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(
        r"`([^`]+)`",
        r"<code style='background:#0f293a; color:#7dd3fc; padding:1px 4px;'>\1</code>",
        escaped,
    )
    return escaped.replace("\n", "<br>")


class _UiBridge(QObject):
    """Thread-safe queue-backed dispatcher to execute callbacks on the Qt main thread."""
    notify = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._queue: "queue.Queue[Callable[[], None]]" = queue.Queue()
        self.notify.connect(self._drain, Qt.ConnectionType.QueuedConnection)

    def post(self, fn: Callable[[], None]):
        self._queue.put(fn)
        self.notify.emit()

    def _drain(self):
        while True:
            try:
                fn = self._queue.get_nowait()
            except queue.Empty:
                break
            try:
                fn()
            except Exception as exc:
                _LOG.exception("UI bridge callback error: %s", exc)


class PromptTextEdit(QPlainTextEdit):
    """Multi-line prompt editor where Enter sends and Shift+Enter inserts a newline."""
    send_requested = Signal()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                self.send_requested.emit()
                return
        super().keyPressEvent(event)


class WatermarkScrollArea(QScrollArea):
    """ScrollArea that paints a subtle centered SVG watermark behind chat cards."""

    def __init__(self, svg_path: str, parent=None):
        super().__init__(parent)
        self._watermark_pixmap: Optional[QPixmap] = None
        if svg_path and os.path.isfile(svg_path):
            try:
                renderer = QSvgRenderer(svg_path)
                if renderer.isValid():
                    pm = QPixmap(340, 340)
                    pm.fill(Qt.GlobalColor.transparent)
                    painter = QPainter(pm)
                    painter.setOpacity(0.055)
                    renderer.render(painter)
                    painter.end()
                    self._watermark_pixmap = pm
            except Exception:
                self._watermark_pixmap = None

    def paintEvent(self, event):
        if self._watermark_pixmap is not None:
            painter = QPainter(self.viewport())
            vp_rect = self.viewport().rect()
            x = (vp_rect.width() - self._watermark_pixmap.width()) // 2
            y = (vp_rect.height() - self._watermark_pixmap.height()) // 2
            painter.drawPixmap(x, y, self._watermark_pixmap)
            painter.end()
        super().paintEvent(event)


DARK_NEON_QSS = """
QMainWindow, QDialog {
    background-color: #0b0f19;
    color: #e2e8f0;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 10pt;
}
QToolBar {
    background-color: #0f1626;
    border-bottom: 1px solid #1e293b;
    spacing: 6px;
    padding: 6px 10px;
}
QStatusBar {
    background-color: #0f1626;
    border-top: 1px solid #1e293b;
    color: #94a3b8;
    font-size: 9pt;
}
QSplitter::handle {
    background-color: #1e293b;
    width: 2px;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
QWidget#SidebarContainer {
    background-color: #0e1422;
}
QFrame#MetaCard {
    background-color: #111827;
    border: 1px solid #1e293b;
    border-radius: 8px;
    padding: 8px;
}
QFrame#ChatBubbleSystem {
    background-color: #111827;
    border: 1px solid #1e3a5f;
    border-left: 3px solid #38bdf8;
    border-radius: 8px;
    padding: 10px 12px;
}
QFrame#ChatBubbleUser {
    background-color: #132238;
    border: 1px solid #0284c7;
    border-radius: 8px;
    padding: 10px 12px;
}
QFrame#ChatBubbleAssistant {
    background-color: #111827;
    border: 1px solid #1e293b;
    border-left: 3px solid #00e5ff;
    border-radius: 8px;
    padding: 10px 12px;
}
QFrame#ImagePreviewFrame {
    background-color: #0b0f19;
    border: 1px solid #1e293b;
    border-radius: 6px;
    padding: 6px;
}
QFrame#ContextTray {
    background-color: #111827;
    border: 1px solid #1e293b;
    border-radius: 6px;
    padding: 4px 8px;
}
QLabel#SectionHeader {
    color: #38bdf8;
    font-weight: 700;
    font-size: 8.5pt;
    letter-spacing: 0.8px;
    margin-top: 4px;
}
QLabel#ChatMeta {
    color: #94a3b8;
    font-size: 8.5pt;
}
QLabel#GpuBadge {
    background-color: #0f293a;
    color: #00e5ff;
    border: 1px solid #0284c7;
    border-radius: 12px;
    padding: 4px 10px;
    font-weight: 600;
    font-size: 9pt;
}
QLabel#FormatBadge {
    background-color: #0f293a;
    color: #38bdf8;
    border: 1px solid #1e3a5f;
    border-radius: 4px;
    padding: 2px 6px;
    font-weight: 700;
    font-size: 8pt;
}
QPushButton {
    background-color: #162033;
    color: #e2e8f0;
    border: 1px solid #26354d;
    border-radius: 6px;
    padding: 5px 11px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #1d2b44;
    border-color: #38bdf8;
}
QPushButton:pressed {
    background-color: #0f172a;
}
QPushButton:checked {
    background-color: #0c3547;
    border-color: #00e5ff;
    color: #00e5ff;
    font-weight: 600;
}
QPushButton#SendButton {
    background-color: #0284c7;
    border-color: #38bdf8;
    color: #ffffff;
    font-weight: 700;
    padding: 8px 16px;
}
QPushButton#SendButton:hover {
    background-color: #0ea5e9;
}
QPushButton#ChipButton {
    background-color: #162238;
    border: 1px solid #0284c7;
    border-radius: 12px;
    padding: 2px 10px;
    font-size: 8.5pt;
    color: #bae6fd;
}
QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget {
    background-color: #0d1320;
    color: #e2e8f0;
    border: 1px solid #26354d;
    border-radius: 6px;
    padding: 4px 8px;
    selection-background-color: #0284c7;
}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #00e5ff;
}
QListWidget::item {
    padding: 5px 8px;
    border-radius: 4px;
}
QListWidget::item:selected {
    background-color: #0c3547;
    color: #00e5ff;
}
QListWidget::item:hover {
    background-color: #172236;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #1e293b;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #00e5ff;
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
}
QProgressBar {
    background-color: #0d1320;
    border: 1px solid #26354d;
    border-radius: 6px;
    text-align: center;
    color: #e2e8f0;
    height: 20px;
}
QProgressBar::chunk {
    background-color: #0284c7;
    border-radius: 5px;
}
QCheckBox {
    spacing: 6px;
    color: #cbd5e1;
}
QScrollBar:vertical {
    background: #0b0f19;
    width: 9px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #26354d;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: #38bdf8;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""


class GGUFpanelWindow(QMainWindow):
    """Main Windows 11 window for GGUFpanel."""

    APP_NAME = "GGUFpanel"
    APP_VERSION = "2.1"

    def __init__(self, initial_file: Optional[str] = None):
        super().__init__()
        self.setWindowTitle(f"{self.APP_NAME} — GGUF Studio & Multimodal Inference")
        self.resize(1220, 820)
        self.setAcceptDrops(True)

        self._ui_bridge = _UiBridge(self)

        # Window icon (.ico preferred on Windows, fallback to .svg)
        ico_path = resource_path("ggufpanel.ico")
        svg_path = resource_path("ggufpanel.svg")
        if os.path.isfile(ico_path):
            self.setWindowIcon(QIcon(ico_path))
        elif os.path.isfile(svg_path):
            self.setWindowIcon(QIcon(svg_path))
        self._svg_path = svg_path

        self.engine = GGUFEngine()
        self.current_reader: Optional[GGUFReader] = None
        self.current_model_path: Optional[str] = None
        self.app_mode: str = "llm"
        self.active_image_profile: str = "z-image-turbo"
        self.image_components: Dict[str, str] = {}
        self.chat_history: List[Dict[str, Any]] = []
        self.context_attachments: List[ContextAttachment] = []
        self._mode_updating = False
        self._is_streaming = False

        self._settings = QSettings("kyledeanml", "GGUFpanel")
        saved_models_dir = str(self._settings.value("models_directory", "") or "").strip()
        if saved_models_dir and os.path.isdir(saved_models_dir):
            default_models_dir = os.path.abspath(saved_models_dir)
        else:
            default_models_dir = os.path.join(os.path.expanduser("~"), "Documents", "models")
            if not os.path.isdir(default_models_dir):
                alt_models = os.path.join(os.path.expanduser("~"), "models")
                default_models_dir = alt_models if os.path.isdir(alt_models) else os.path.join(os.path.expanduser("~"), "Documents")
        self.models_directory = default_models_dir
        self._settings.setValue("models_directory", self.models_directory)

        saved_output_dir = str(self._settings.value("output_directory", "") or "").strip()
        self.output_directory = (
            os.path.abspath(saved_output_dir)
            if saved_output_dir
            else os.path.join(os.path.expanduser("~"), "Pictures", "GGUFpanel")
        )
        self._settings.setValue("output_directory", self.output_directory)

        self._build_toolbar()
        self._build_main_area()
        self._build_status_bar()
        self._setup_shortcuts()

        self.refresh_model_browser()
        self._refresh_context_tray()
        self._update_mode_ui()

        if initial_file and os.path.isfile(initial_file):
            self.load_model(initial_file)

    def showEvent(self, event):
        super().showEvent(event)
        apply_windows11_dark_titlebar(int(self.winId()))

    def closeEvent(self, event):
        self.engine.stop_all()
        super().closeEvent(event)

    def _ui_call(self, fn: Callable[[], None]):
        self._ui_bridge.post(fn)

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if not path or not os.path.isfile(path):
                continue
            ext = os.path.splitext(path)[1].lower()
            if ext in SUPPORTED_MODEL_EXTENSIONS:
                self.load_model(path)
            else:
                self.add_context_file(path)

    def _setup_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.on_open_file)
        QShortcut(QKeySequence("Ctrl+B"), self, activated=self.on_browse_models_dialog)
        QShortcut(QKeySequence("Ctrl+L"), self, activated=self.on_load_context_files)

    def _build_toolbar(self):
        tb = QToolBar("Main Toolbar")
        tb.setMovable(False)
        tb.setIconSize(QSize(18, 18))
        self.addToolBar(tb)

        btn_open = QPushButton("📂 Open")
        btn_open.setToolTip("Open Model File (Ctrl+O)")
        btn_open.clicked.connect(self.on_open_file)
        tb.addWidget(btn_open)

        btn_browse = QPushButton("🗂 Model Files")
        btn_browse.setToolTip("Browse & Filter Model Files (.gguf, .safetensors, .pt, .bin, .onnx) (Ctrl+B)")
        btn_browse.clicked.connect(self.on_browse_models_dialog)
        tb.addWidget(btn_browse)

        btn_ctx = QPushButton("📎 Load Context")
        btn_ctx.setToolTip("Load Files into Context (.pdf, .docx, .py, .csv, .xlsx, .json, .md, images) (Ctrl+L)")
        btn_ctx.clicked.connect(self.on_load_context_files)
        tb.addWidget(btn_ctx)

        btn_clear = QPushButton("🗑 Clear")
        btn_clear.setToolTip("Clear Session History")
        btn_clear.clicked.connect(self.clear_chat)
        tb.addWidget(btn_clear)

        tb.addSeparator()

        self.btn_mode_llm = QPushButton("💬 LLM Chat")
        self.btn_mode_llm.setCheckable(True)
        self.btn_mode_llm.setChecked(True)
        self.btn_mode_llm.setToolTip("Switch to Local LLM Chat Mode (llama-server)")
        self.btn_mode_llm.clicked.connect(lambda: self.set_mode("llm"))
        tb.addWidget(self.btn_mode_llm)

        self.btn_mode_image = QPushButton("🎨 Image Gen")
        self.btn_mode_image.setCheckable(True)
        self.btn_mode_image.setChecked(False)
        self.btn_mode_image.setToolTip("Switch to Text-to-Image GGUF Diffusion Mode (sd-cli)")
        self.btn_mode_image.clicked.connect(lambda: self.set_mode("image"))
        tb.addWidget(self.btn_mode_image)

        btn_t2i = QPushButton("⬇ T2I Models")
        btn_t2i.setToolTip("Recommended GGUF Text-to-Image Models & Model Downloader")
        btn_t2i.clicked.connect(self.on_show_t2i_setup_dialog)
        tb.addWidget(btn_t2i)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)

        gpu_info = self.engine.get_gpu_info()
        if gpu_info["cuda_available"]:
            gpu_text = f"⚡ {gpu_info['device_name']} ({gpu_info['vram_gb']}GB VRAM)"
        else:
            gpu_text = "💻 CPU Inference"
        self.gpu_badge = QLabel(gpu_text)
        self.gpu_badge.setObjectName("GpuBadge")
        tb.addWidget(self.gpu_badge)

        self.btn_toggle_sidebar = QPushButton("◧ Inspector")
        self.btn_toggle_sidebar.setCheckable(True)
        self.btn_toggle_sidebar.setChecked(True)
        self.btn_toggle_sidebar.setToolTip("Toggle Model Inspector Sidebar")
        self.btn_toggle_sidebar.clicked.connect(self._on_toggle_sidebar)
        tb.addWidget(self.btn_toggle_sidebar)

    def _build_main_area(self):
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(self.splitter)

        # Left Sidebar
        self.sidebar_scroll = QScrollArea()
        self.sidebar_scroll.setWidgetResizable(True)
        self.sidebar_scroll.setMinimumWidth(310)
        self.sidebar_scroll.setMaximumWidth(460)

        sidebar_widget = QWidget()
        sidebar_widget.setObjectName("SidebarContainer")
        sidebar_layout = QVBoxLayout(sidebar_widget)
        sidebar_layout.setContentsMargins(12, 12, 12, 12)
        sidebar_layout.setSpacing(10)

        # 1. Model Files Browser
        brow_hdr = QHBoxLayout()
        lbl_browser = QLabel("MODEL FILES BROWSER")
        lbl_browser.setObjectName("SectionHeader")
        brow_hdr.addWidget(lbl_browser)
        brow_hdr.addStretch()

        btn_refresh = QPushButton("↻")
        btn_refresh.setToolTip("Rescan Model Files")
        btn_refresh.setFixedWidth(30)
        btn_refresh.clicked.connect(self.refresh_model_browser)
        brow_hdr.addWidget(btn_refresh)

        btn_pick_dir = QPushButton("📁")
        btn_pick_dir.setToolTip("Select Models Directory")
        btn_pick_dir.setFixedWidth(32)
        btn_pick_dir.clicked.connect(self.on_select_models_folder)
        brow_hdr.addWidget(btn_pick_dir)
        sidebar_layout.addLayout(brow_hdr)

        browser_card = QFrame()
        browser_card.setObjectName("MetaCard")
        bc_layout = QVBoxLayout(browser_card)
        bc_layout.setSpacing(6)

        self.models_dir_label = QLabel(f"Folder: {self.models_directory}")
        self.models_dir_label.setObjectName("ChatMeta")
        self.models_dir_label.setWordWrap(True)
        self.models_dir_label.setToolTip(self.models_directory)
        bc_layout.addWidget(self.models_dir_label)

        filter_row = QHBoxLayout()
        lbl_ft = QLabel("Filter:")
        lbl_ft.setObjectName("ChatMeta")
        self.type_filter_combo = QComboBox()
        self.type_filters = [
            ("All Models & Companions", SUPPORTED_MODEL_EXTENSIONS, "all"),
            ("Runnable Models (LLM + Image)", SUPPORTED_MODEL_EXTENSIONS, "runnable"),
            ("LLM Chat Models", (".gguf",), "llm"),
            ("Image Gen Models (T2I)", SUPPORTED_MODEL_EXTENSIONS, "image"),
            ("Companion Files (VAE / Encoders)", SUPPORTED_MODEL_EXTENSIONS, "companion"),
            ("GGUF (.gguf)", (".gguf",), "all"),
            ("SafeTensors (.safetensors)", (".safetensors",), "all"),
            ("PyTorch (.pt, .pth)", (".pt", ".pth"), "all"),
            ("Binary Weights (.bin)", (".bin",), "all"),
            ("ONNX (.onnx)", (".onnx",), "all"),
        ]
        for label_text, _exts, _role in self.type_filters:
            self.type_filter_combo.addItem(label_text)
        self.type_filter_combo.currentIndexChanged.connect(self.refresh_model_browser)
        filter_row.addWidget(lbl_ft)
        filter_row.addWidget(self.type_filter_combo, 1)
        bc_layout.addLayout(filter_row)

        self.model_list_widget = QListWidget()
        self.model_list_widget.setMinimumHeight(180)
        self.model_list_widget.setMaximumHeight(280)
        self.model_list_widget.itemClicked.connect(self._on_model_list_clicked)
        bc_layout.addWidget(self.model_list_widget)
        sidebar_layout.addWidget(browser_card)

        # 2. Model Specification Card
        lbl_meta = QLabel("MODEL SPECIFICATION")
        lbl_meta.setObjectName("SectionHeader")
        sidebar_layout.addWidget(lbl_meta)

        meta_card = QFrame()
        meta_card.setObjectName("MetaCard")
        meta_layout = QVBoxLayout(meta_card)
        meta_layout.setSpacing(4)
        self.meta_labels: Dict[str, QLabel] = {}
        for key in ["Model", "Arch", "Params", "Format", "Context", "Blocks", "File Size"]:
            row = QHBoxLayout()
            k_lbl = QLabel(f"{key}:")
            k_lbl.setObjectName("ChatMeta")
            v_lbl = QLabel("—")
            v_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            v_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            row.addWidget(k_lbl)
            row.addWidget(v_lbl, 1)
            meta_layout.addLayout(row)
            self.meta_labels[key] = v_lbl
        sidebar_layout.addWidget(meta_card)

        # 3A. LLM Controls
        self.llm_controls_box = QWidget()
        llm_layout = QVBoxLayout(self.llm_controls_box)
        llm_layout.setContentsMargins(0, 0, 0, 0)
        llm_layout.setSpacing(8)

        lbl_tuning = QLabel("INFERENCE & GPU TUNING")
        lbl_tuning.setObjectName("SectionHeader")
        llm_layout.addWidget(lbl_tuning)

        tune_card = QFrame()
        tune_card.setObjectName("MetaCard")
        tune_layout = QVBoxLayout(tune_card)
        self.gpu_layers_label = QLabel("GPU Layers (-ngl): 33")
        self.gpu_layers_slider = QSlider(Qt.Orientation.Horizontal)
        self.gpu_layers_slider.setRange(0, 80)
        self.gpu_layers_slider.setValue(33)
        self.gpu_layers_slider.valueChanged.connect(
            lambda v: self.gpu_layers_label.setText(f"GPU Layers (-ngl): {v}")
        )
        tune_layout.addWidget(self.gpu_layers_label)
        tune_layout.addWidget(self.gpu_layers_slider)
        llm_layout.addWidget(tune_card)

        lbl_role = QLabel("SYSTEM ROLE TEMPLATE")
        lbl_role.setObjectName("SectionHeader")
        llm_layout.addWidget(lbl_role)

        self.sys_templates = {
            "General Assistant": "You are a knowledgeable, direct, and concise AI assistant.",
            "Python & CUDA Engineer": "You are an expert Windows 11, Python 3, and CUDA systems engineer. Provide clean, production-ready code.",
            "3D & Vision Specialist": "You are an expert in Blender, 3D modeling, rendering, and computer vision.",
            "Creative Writer": "You are an imaginative creative collaborator and writer.",
        }
        self.sys_combo = QComboBox()
        for name in self.sys_templates:
            self.sys_combo.addItem(name)
        self.sys_combo.currentTextChanged.connect(self._on_template_changed)
        llm_layout.addWidget(self.sys_combo)

        self.sys_prompt_edit = QPlainTextEdit(self.sys_templates["General Assistant"])
        self.sys_prompt_edit.setFixedHeight(78)
        llm_layout.addWidget(self.sys_prompt_edit)

        sidebar_layout.addWidget(self.llm_controls_box)

        # 3B. Image Generation Controls
        self.image_controls_box = QWidget()
        img_layout = QVBoxLayout(self.image_controls_box)
        img_layout.setContentsMargins(0, 0, 0, 0)
        img_layout.setSpacing(8)

        lbl_prof = QLabel("IMAGE DIFFUSION PROFILE")
        lbl_prof.setObjectName("SectionHeader")
        img_layout.addWidget(lbl_prof)

        prof_card = QFrame()
        prof_card.setObjectName("MetaCard")
        prof_layout = QVBoxLayout(prof_card)
        self.img_profile_combo = QComboBox()
        self._img_profile_ids = list(IMAGE_PROFILES.keys())
        for pid in self._img_profile_ids:
            self.img_profile_combo.addItem(IMAGE_PROFILES[pid].display_name)
        self.img_profile_combo.currentIndexChanged.connect(self._on_image_profile_changed)
        prof_layout.addWidget(self.img_profile_combo)

        self.img_vram_note_label = QLabel("")
        self.img_vram_note_label.setWordWrap(True)
        self.img_vram_note_label.setObjectName("ChatMeta")
        prof_layout.addWidget(self.img_vram_note_label)
        img_layout.addWidget(prof_card)

        comp_hdr = QHBoxLayout()
        lbl_comp = QLabel("COMPANION FILES (VAE / ENCODERS)")
        lbl_comp.setObjectName("SectionHeader")
        comp_hdr.addWidget(lbl_comp)
        comp_hdr.addStretch()
        btn_auto = QPushButton("Auto-Detect")
        btn_auto.clicked.connect(lambda: self._auto_discover_image_components(notify=True))
        comp_hdr.addWidget(btn_auto)
        img_layout.addLayout(comp_hdr)

        self.comp_card = QFrame()
        self.comp_card.setObjectName("MetaCard")
        comp_layout = QVBoxLayout(self.comp_card)
        comp_layout.setSpacing(6)
        self.comp_rows: Dict[str, Dict[str, Any]] = {}
        for comp_key, comp_title in COMPONENT_LABELS.items():
            c_box = QWidget()
            c_l = QVBoxLayout(c_box)
            c_l.setContentsMargins(0, 0, 0, 0)
            c_l.setSpacing(3)
            top_r = QHBoxLayout()
            c_lbl = QLabel(comp_title)
            c_lbl.setObjectName("ChatMeta")
            top_r.addWidget(c_lbl, 1)
            clr_btn = QPushButton("✕")
            clr_btn.setFixedWidth(26)
            clr_btn.clicked.connect(lambda _=False, k=comp_key: self._set_component_path(k, ""))
            top_r.addWidget(clr_btn)
            br_btn = QPushButton("Browse")
            br_btn.clicked.connect(lambda _=False, k=comp_key: self._on_browse_component(k))
            top_r.addWidget(br_btn)
            c_l.addLayout(top_r)

            entry = QLineEdit()
            entry.setPlaceholderText("Not set (auto-detected if present)")
            entry.textChanged.connect(lambda txt, k=comp_key: self._on_component_entry_changed(k, txt))
            c_l.addWidget(entry)
            comp_layout.addWidget(c_box)
            self.comp_rows[comp_key] = {"box": c_box, "entry": entry, "label": c_lbl}
        img_layout.addWidget(self.comp_card)

        lbl_gen = QLabel("GENERATION PARAMETERS")
        lbl_gen.setObjectName("SectionHeader")
        img_layout.addWidget(lbl_gen)

        gen_card = QFrame()
        gen_card.setObjectName("MetaCard")
        gen_l = QVBoxLayout(gen_card)
        gen_l.setSpacing(6)

        res_row = QHBoxLayout()
        res_lbl = QLabel("Size:")
        res_lbl.setObjectName("ChatMeta")
        self.img_res_combo = QComboBox()
        self._res_presets = [
            ("1024 × 1024 (1:1)", 1024, 1024),
            ("1024 × 768 (4:3)", 1024, 768),
            ("768 × 1024 (3:4)", 768, 1024),
            ("1280 × 720 (16:9)", 1280, 720),
            ("720 × 1280 (9:16)", 720, 1280),
            ("512 × 512 (Fast)", 512, 512),
        ]
        for r_label, _w, _h in self._res_presets:
            self.img_res_combo.addItem(r_label)
        self.img_res_combo.currentIndexChanged.connect(self._on_res_preset_changed)
        res_row.addWidget(res_lbl)
        res_row.addWidget(self.img_res_combo, 1)
        gen_l.addLayout(res_row)

        wh_row = QHBoxLayout()
        self.img_width_spin = QSpinBox()
        self.img_width_spin.setRange(256, 2048)
        self.img_width_spin.setSingleStep(64)
        self.img_width_spin.setValue(1024)
        self.img_height_spin = QSpinBox()
        self.img_height_spin.setRange(256, 2048)
        self.img_height_spin.setSingleStep(64)
        self.img_height_spin.setValue(1024)
        wh_row.addWidget(QLabel("W:"))
        wh_row.addWidget(self.img_width_spin, 1)
        wh_row.addWidget(QLabel("H:"))
        wh_row.addWidget(self.img_height_spin, 1)
        gen_l.addLayout(wh_row)

        sc_row = QHBoxLayout()
        self.img_steps_spin = QSpinBox()
        self.img_steps_spin.setRange(1, 100)
        self.img_steps_spin.setValue(8)
        self.img_cfg_spin = QDoubleSpinBox()
        self.img_cfg_spin.setRange(0.0, 20.0)
        self.img_cfg_spin.setSingleStep(0.5)
        self.img_cfg_spin.setDecimals(1)
        self.img_cfg_spin.setValue(1.0)
        sc_row.addWidget(QLabel("Steps:"))
        sc_row.addWidget(self.img_steps_spin, 1)
        sc_row.addWidget(QLabel("CFG:"))
        sc_row.addWidget(self.img_cfg_spin, 1)
        gen_l.addLayout(sc_row)

        ss_row = QHBoxLayout()
        self.img_sampler_combo = QComboBox()
        self._samplers = ["euler", "euler_a", "heun", "dpm2", "dpm++2m", "dpm++2mv2", "dpm++2sa", "lcm"]
        for smp in self._samplers:
            self.img_sampler_combo.addItem(smp)
        self.img_seed_spin = QSpinBox()
        self.img_seed_spin.setRange(-1, 2147483647)
        self.img_seed_spin.setValue(-1)
        self.img_seed_spin.setToolTip("-1 for random seed")
        ss_row.addWidget(QLabel("Sampler:"))
        ss_row.addWidget(self.img_sampler_combo, 1)
        ss_row.addWidget(QLabel("Seed:"))
        ss_row.addWidget(self.img_seed_spin, 1)
        gen_l.addLayout(ss_row)

        neg_lbl = QLabel("Negative Prompt (optional):")
        neg_lbl.setObjectName("ChatMeta")
        self.img_neg_entry = QLineEdit()
        self.img_neg_entry.setPlaceholderText("blurry, low quality, distorted...")
        gen_l.addWidget(neg_lbl)
        gen_l.addWidget(self.img_neg_entry)

        self.chk_clip_on_cpu = QCheckBox("Offload Text Encoders to CPU (--backend te=cpu)")
        self.chk_offload_cpu = QCheckBox("Offload Weights to CPU (--offload-to-cpu)")
        self.chk_vae_tiling = QCheckBox("VAE Tiling (--vae-tiling)")
        self.chk_flash_attn = QCheckBox("Flash Attention (--flash-attn on)")
        self.chk_flash_attn.setChecked(True)
        for chk in (self.chk_clip_on_cpu, self.chk_offload_cpu, self.chk_vae_tiling, self.chk_flash_attn):
            gen_l.addWidget(chk)

        out_row = QHBoxLayout()
        btn_out_dir = QPushButton("Output Folder...")
        btn_out_dir.clicked.connect(self._on_select_output_folder)
        btn_open_out = QPushButton("Open")
        btn_open_out.clicked.connect(lambda: self._open_path_in_desktop(self.output_directory))
        out_row.addWidget(btn_out_dir, 1)
        out_row.addWidget(btn_open_out)
        gen_l.addLayout(out_row)

        img_layout.addWidget(gen_card)
        sidebar_layout.addWidget(self.image_controls_box)
        sidebar_layout.addStretch(1)

        self.sidebar_scroll.setWidget(sidebar_widget)
        self.splitter.addWidget(self.sidebar_scroll)

        # Right Column: Chat & Studio Workspace
        workspace = QWidget()
        ws_layout = QVBoxLayout(workspace)
        ws_layout.setContentsMargins(0, 0, 0, 0)
        ws_layout.setSpacing(0)

        self.chat_scroll = WatermarkScrollArea(self._svg_path)
        self.chat_scroll.setWidgetResizable(True)
        self.chat_container = QWidget()
        self.chat_container.setStyleSheet("background-color: transparent;")
        self.chat_messages_layout = QVBoxLayout(self.chat_container)
        self.chat_messages_layout.setContentsMargins(20, 16, 20, 16)
        self.chat_messages_layout.setSpacing(12)
        self.chat_messages_layout.addStretch(1)
        self.chat_scroll.setWidget(self.chat_container)
        ws_layout.addWidget(self.chat_scroll, 1)

        self._add_welcome_message()

        # Bottom Input Area
        input_container = QWidget()
        in_layout = QVBoxLayout(input_container)
        in_layout.setContentsMargins(16, 6, 16, 10)
        in_layout.setSpacing(6)

        self.context_tray = QFrame()
        self.context_tray.setObjectName("ContextTray")
        tray_l = QHBoxLayout(self.context_tray)
        tray_l.setContentsMargins(8, 4, 8, 4)
        ctx_lbl = QLabel("CONTEXT FILES:")
        ctx_lbl.setObjectName("ChatMeta")
        tray_l.addWidget(ctx_lbl)

        self.chips_layout = QHBoxLayout()
        self.chips_layout.setSpacing(6)
        tray_l.addLayout(self.chips_layout, 1)

        btn_clr_ctx = QPushButton("Clear Context")
        btn_clr_ctx.clicked.connect(self.clear_context_files)
        tray_l.addWidget(btn_clr_ctx)
        in_layout.addWidget(self.context_tray)

        prompt_row = QHBoxLayout()
        prompt_row.setSpacing(8)
        btn_attach = QPushButton("📎\nLoad File")
        btn_attach.setFixedHeight(64)
        btn_attach.setToolTip("Load Context Files (Ctrl+L)")
        btn_attach.clicked.connect(self.on_load_context_files)
        prompt_row.addWidget(btn_attach)

        self.input_edit = PromptTextEdit()
        self.input_edit.setPlaceholderText("Type your prompt here... (Enter to send, Shift+Enter for newline)")
        self.input_edit.setFixedHeight(64)
        self.input_edit.send_requested.connect(self.on_send)
        prompt_row.addWidget(self.input_edit, 1)

        self.btn_send = QPushButton("Send ➤")
        self.btn_send.setObjectName("SendButton")
        self.btn_send.setFixedHeight(64)
        self.btn_send.clicked.connect(self.on_send)
        prompt_row.addWidget(self.btn_send)

        in_layout.addLayout(prompt_row)
        ws_layout.addWidget(input_container)
        self.splitter.addWidget(workspace)
        self.splitter.setSizes([360, 860])

    def _build_status_bar(self):
        sb = QStatusBar()
        self.setStatusBar(sb)
        self.status_model_label = QLabel("Model: None loaded")
        self.status_gpu_label = QLabel("GPU: Standby")
        self.status_tokens_label = QLabel("Tokens: 0")
        sb.addWidget(self.status_model_label, 1)
        sb.addPermanentWidget(self.status_gpu_label)
        sb.addPermanentWidget(QLabel("  |  "))
        sb.addPermanentWidget(self.status_tokens_label)

    def _add_welcome_message(self):
        self._add_system_message(
            "Welcome to **GGUFpanel for Windows 11**.\n\n"
            "• Click any model in the **Model Files Browser** on the left (or drag & drop a `.gguf` file here) to inspect and load it.\n"
            "• **Text-to-Image (GGUF)**: Load a diffusion GGUF (**Z-Image-Turbo**, **FLUX.1-dev**, **Qwen-Image-2.1**, **SD 3.5**) or click **⬇ T2I Models** in the toolbar.\n"
            "• Click **📎 Load File (Ctrl+L)** to attach `.pdf`, `.docx`, `.py`, `.csv`, `.xlsx`, `.json`, `.md`, or reference images.\n"
            "• Type your prompt below and press **Enter** (or click **Send**)."
        )

    def _on_toggle_sidebar(self, checked: bool):
        self.sidebar_scroll.setVisible(checked)

    def _on_template_changed(self, name: str):
        if name in self.sys_templates:
            self.sys_prompt_edit.setPlainText(self.sys_templates[name])

    def refresh_model_browser(self):
        self.model_list_widget.clear()
        if hasattr(self, "models_dir_label"):
            self.models_dir_label.setText(f"Folder: {self.models_directory}")
            self.models_dir_label.setToolTip(self.models_directory)

        idx = self.type_filter_combo.currentIndex()
        if idx < 0 or idx >= len(self.type_filters):
            idx = 0
        _label, allowed_exts, role_filter = self.type_filters[idx]

        entries: List[Tuple[int, str, str, str, str, str, str]] = []
        if os.path.isdir(self.models_directory):
            for root, _dirs, files in os.walk(self.models_directory):
                for fname in sorted(files):
                    ext = os.path.splitext(fname)[1].lower()
                    if ext not in allowed_exts:
                        continue
                    fpath = os.path.join(root, fname)
                    try:
                        st = os.stat(fpath)
                        if not stat.S_ISREG(st.st_mode):
                            continue
                        sz_mb = st.st_size / (1024 ** 2)
                        sz_txt = f"{sz_mb / 1024:.2f} GB" if sz_mb >= 1024 else f"{sz_mb:.0f} MB"
                    except OSError:
                        continue

                    tag = ext.upper().lstrip(".") or "MODEL"
                    category = "llm"
                    sort_group = 0
                    tooltip = fpath
                    try:
                        reader = GGUFReader(fpath)
                        if reader.is_image_model:
                            tag = "T2I"
                            category = "image"
                            sort_group = 1
                            prof_obj = IMAGE_PROFILES.get(reader.image_profile)
                            prof_name = prof_obj.display_name if prof_obj else reader.image_profile
                            tooltip = (
                                f"{fpath}\nType: Image Diffusion ({prof_name})\n"
                                f"Params: {reader.parameter_count} | Format: {reader.file_type_desc}"
                            )
                        elif reader.companion_role == "vae":
                            tag = "VAE"
                            category = "companion"
                            sort_group = 3
                            tooltip = (
                                f"{fpath}\nType: Companion VAE (auto-paired with diffusion models)\n"
                                f"Arch: {reader.architecture} | Format: {reader.file_type_desc}"
                            )
                        elif reader.companion_role in ("text_encoder", "mmproj"):
                            tag = "ENC"
                            category = "companion"
                            sort_group = 2
                            extra = " (also runnable as chat LLM)" if not reader.is_companion_only else " (companion encoder)"
                            tooltip = (
                                f"{fpath}\nType: Companion Text Encoder{extra}\n"
                                f"Arch: {reader.architecture} | Params: {reader.parameter_count} | Format: {reader.file_type_desc}"
                            )
                        else:
                            tag = "LLM" if reader.is_gguf else (ext.upper().lstrip(".") or "MODEL")
                            category = "llm"
                            sort_group = 0
                            tooltip = (
                                f"{fpath}\nType: Chat LLM ({reader.architecture})\n"
                                f"Params: {reader.parameter_count} | Format: {reader.file_type_desc}"
                            )
                    except Exception:
                        pass

                    if role_filter == "runnable" and category not in ("llm", "image"):
                        continue
                    if role_filter in ("llm", "image", "companion") and category != role_filter:
                        continue

                    entries.append((sort_group, fname.lower(), fname, fpath, tag, sz_txt, tooltip))

        if not entries:
            item = QListWidgetItem(f"No matching models in {self.models_directory}")
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.model_list_widget.addItem(item)
            return

        entries.sort(key=lambda e: (e[0], e[1]))
        for _grp, _low, fname, fpath, tag, sz_txt, tooltip in entries:
            item = QListWidgetItem(f"[{tag}] {fname} ({sz_txt})")
            item.setData(Qt.ItemDataRole.UserRole, fpath)
            item.setToolTip(tooltip)
            self.model_list_widget.addItem(item)

    def _on_model_list_clicked(self, item: QListWidgetItem):
        fpath = item.data(Qt.ItemDataRole.UserRole)
        if fpath and os.path.isfile(fpath):
            self.load_model(fpath)

    def on_select_models_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Models Directory", self.models_directory)
        if folder:
            self.models_directory = os.path.abspath(folder)
            self._settings.setValue("models_directory", self.models_directory)
            self.refresh_model_browser()
            if self.app_mode == "image":
                self._auto_discover_image_components(notify=False)

    def on_open_file(self):
        exts = " ".join(f"*{e}" for e in SUPPORTED_MODEL_EXTENSIONS)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Model File",
            self.models_directory,
            f"Supported Models ({exts});;All Files (*.*)",
        )
        if path:
            self.load_model(path)

    def on_browse_models_dialog(self):
        self.on_open_file()

    def load_model(self, file_path: str):
        try:
            file_path = os.path.abspath(file_path)
            _LOG.info("Loading model: %s", file_path)
            self.current_reader = GGUFReader(file_path)
            self.current_model_path = file_path
            summary = self.current_reader.get_summary()

            self.meta_labels["Model"].setText(summary["Filename"])
            self.meta_labels["Arch"].setText(summary["Architecture"])
            self.meta_labels["Params"].setText(summary["Parameters"])
            self.meta_labels["Format"].setText(summary["Quantization"])
            self.meta_labels["Context"].setText(
                "Diffusion"
                if self.current_reader.is_image_model
                else ("Companion" if self.current_reader.is_companion_only else str(summary["Context Length"]))
            )
            self.meta_labels["Blocks"].setText(str(summary["Layers (Blocks)"]))
            self.meta_labels["File Size"].setText(summary["Size"])

            blocks = summary["Layers (Blocks)"]
            if blocks > 0:
                self.gpu_layers_slider.setRange(0, blocks + 4)
                self.gpu_layers_slider.setValue(blocks + 1)

            self.status_model_label.setText(f"Model: {summary['Filename']} ({summary['Quantization']})")

            if self.current_reader.is_image_model:
                self.engine.stop_server()
                profile_id = self.current_reader.image_profile or "z-image-turbo"
                self.set_mode("image")
                self._select_image_profile(profile_id, apply_defaults=True)
                self._auto_discover_image_components(notify=False)
                profile = IMAGE_PROFILES.get(self.active_image_profile)
                req_keys = profile.required_components if profile else ()
                missing = [COMPONENT_LABELS.get(k, k) for k in req_keys if not self.image_components.get(k)]
                sd_cli = self.engine.find_sd_cli()

                comp_lines = []
                for k in req_keys:
                    val = self.image_components.get(k, "")
                    st = f"`{os.path.basename(val)}`" if val else "⚠️ Missing (set in sidebar or click ⬇ T2I Models)"
                    comp_lines.append(f"  - **{COMPONENT_LABELS.get(k, k)}**: {st}")
                comp_summary = "\n".join(comp_lines) if comp_lines else "  - Self-contained checkpoint"
                sd_status = f"`{sd_cli}`" if sd_cli else "⚠️ `sd-cli.exe` not found"

                self.status_gpu_label.setText(
                    f"GPU: Image Gen Ready ({profile.display_name if profile else profile_id})"
                    if not missing and sd_cli
                    else "GPU: Image Model Loaded (Check Companion Files)"
                )
                self._add_system_message(
                    f"Loaded Text-to-Image Model: **{summary['Filename']}**\n\n"
                    f"• **Detected Profile**: {profile.display_name if profile else profile_id}\n"
                    f"• **Parameters**: {summary['Parameters']}  |  **Quantization**: {summary['Quantization']}\n"
                    f"• **Backend (`sd-cli`)**: {sd_status}\n"
                    f"• **Companion Files**:\n{comp_summary}\n\n"
                    f"Type an image prompt below and press **Enter** to generate!"
                )
            elif self.current_reader.is_companion_only:
                role_names = {
                    "vae": "VAE Autoencoder",
                    "text_encoder": "Text Encoder",
                    "mmproj": "Vision Projector (mmproj)",
                }
                role_label = role_names.get(self.current_reader.companion_role, "Companion Component")
                self.status_gpu_label.setText(f"Companion File: {role_label}")
                self._add_system_message(
                    f"Inspected Companion File: **{summary['Filename']}**\n\n"
                    f"• **Role**: {role_label}\n"
                    f"• **Architecture**: {summary['Architecture']}\n"
                    f"• **Parameters**: {summary['Parameters']}  |  **Format**: {summary['Quantization']}\n\n"
                    f"ℹ️ This file is automatically paired by GGUFpanel when you select a **[T2I]** diffusion model in the Model Files Browser."
                )
            else:
                self.set_mode("llm")
                self._add_system_message(
                    f"Loaded Model: **{summary['Filename']}**\n\n"
                    f"• **Architecture**: {summary['Architecture']}\n"
                    f"• **Parameters**: {summary['Parameters']}\n"
                    f"• **Format / Quantization**: {summary['Quantization']}\n"
                    f"• **Context Window**: {summary['Context Length']} tokens\n"
                    f"• **Transformer Blocks**: {blocks}"
                )

                if self.current_reader.is_gguf:
                    ngl = self.gpu_layers_slider.value()
                    self.status_gpu_label.setText("GPU: Loading model into VRAM...")

                    def bg_warm():
                        try:
                            started = self.engine.start_llama_server(
                                model_path=file_path,
                                n_gpu_layers=ngl,
                                port=self.engine.server_port,
                                on_ready=lambda: self._ui_call(
                                    lambda: self.status_gpu_label.setText("GPU: Ready & Loaded")
                                ),
                            )
                            active_proc = self.engine.current_process
                            if not started:
                                _LOG.error("bg_warm failed to start llama-server for %s", file_path)
                                self._ui_call(
                                    lambda: self.status_gpu_label.setText("GPU: llama-server.exe not found")
                                )
                                return
                            if self.engine.wait_until_ready(timeout=60.0, proc=active_proc):
                                _LOG.info("bg_warm ready on port %d", self.engine.server_port)
                                self._ui_call(
                                    lambda: self.status_gpu_label.setText("GPU: Ready & Loaded")
                                )
                            elif active_proc and active_proc.poll() is not None:
                                _LOG.error("llama-server exited early during warm-up (code %s)", active_proc.returncode)
                                self._ui_call(
                                    lambda: self.status_gpu_label.setText(f"GPU: Server exited (code {active_proc.returncode})")
                                )
                        except Exception as exc:
                            _LOG.exception("bg_warm exception: %s", exc)
                            self._ui_call(
                                lambda e=str(exc): self.status_gpu_label.setText(f"GPU: Load error ({e})")
                            )

                    threading.Thread(target=bg_warm, daemon=True).start()
        except Exception as exc:
            self._add_system_message(f"⚠️ Error reading model file: {exc}")

    def set_mode(self, mode_name: str):
        if mode_name not in ("llm", "image"):
            return
        self.app_mode = mode_name
        self._mode_updating = True
        self.btn_mode_llm.setChecked(mode_name == "llm")
        self.btn_mode_image.setChecked(mode_name == "image")
        self._mode_updating = False
        self._update_mode_ui()

    def _update_mode_ui(self):
        is_img = self.app_mode == "image"
        self.llm_controls_box.setVisible(not is_img)
        self.image_controls_box.setVisible(is_img)
        if is_img:
            self.btn_send.setText("Generate 🎨")
            self.input_edit.setPlaceholderText("Describe the image to generate... (Enter to generate)")
            self._select_image_profile(self.active_image_profile, apply_defaults=False)
        else:
            self.btn_send.setText("Send ➤")
            self.input_edit.setPlaceholderText("Type your prompt here... (Enter to send, Shift+Enter for newline)")

    def _select_image_profile(self, profile_id: str, apply_defaults: bool = True):
        if profile_id not in IMAGE_PROFILES:
            return
        self.active_image_profile = profile_id
        idx = self._img_profile_ids.index(profile_id)
        self.img_profile_combo.blockSignals(True)
        self.img_profile_combo.setCurrentIndex(idx)
        self.img_profile_combo.blockSignals(False)

        prof = IMAGE_PROFILES[profile_id]
        self.img_vram_note_label.setText(prof.vram_note)
        self._update_component_visibility()

        if apply_defaults:
            self.img_width_spin.setValue(prof.default_width)
            self.img_height_spin.setValue(prof.default_height)
            for r_idx, (_r_lbl, r_w, r_h) in enumerate(self._res_presets):
                if r_w == prof.default_width and r_h == prof.default_height:
                    self.img_res_combo.blockSignals(True)
                    self.img_res_combo.setCurrentIndex(r_idx)
                    self.img_res_combo.blockSignals(False)
                    break
            self.img_steps_spin.setValue(prof.default_steps)
            self.img_cfg_spin.setValue(prof.default_cfg)
            if prof.default_sampler in self._samplers:
                self.img_sampler_combo.setCurrentIndex(self._samplers.index(prof.default_sampler))
            self.chk_clip_on_cpu.setChecked(prof.default_clip_on_cpu)
            self.chk_offload_cpu.setChecked(prof.default_offload_to_cpu)
            self.chk_vae_tiling.setChecked(prof.default_vae_tiling)
            self.chk_flash_attn.setChecked(prof.default_flash_attn)

    def _on_image_profile_changed(self, idx: int):
        if 0 <= idx < len(self._img_profile_ids):
            self._select_image_profile(self._img_profile_ids[idx], apply_defaults=True)
            self._auto_discover_image_components(notify=False)

    def _update_component_visibility(self):
        prof = IMAGE_PROFILES.get(self.active_image_profile)
        visible_keys = set(prof.required_components + prof.optional_components) if prof else set(COMPONENT_LABELS.keys())
        for k, row in self.comp_rows.items():
            row["box"].setVisible(k in visible_keys)

    def _set_component_path(self, comp_key: str, path: str):
        self.image_components[comp_key] = path
        if comp_key in self.comp_rows:
            entry = self.comp_rows[comp_key]["entry"]
            if entry.text() != path:
                entry.setText(path)

    def _on_component_entry_changed(self, comp_key: str, txt: str):
        self.image_components[comp_key] = txt.strip()

    def _on_browse_component(self, comp_key: str):
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"Select {COMPONENT_LABELS.get(comp_key, comp_key)}",
            self.models_directory,
            "Model Files (*.gguf *.safetensors *.pt *.bin);;All Files (*.*)",
        )
        if path:
            self._set_component_path(comp_key, path)

    def _auto_discover_image_components(self, notify: bool = False) -> Dict[str, str]:
        found = auto_discover_components(
            self.current_model_path or "",
            self.active_image_profile,
            extra_dirs=[self.models_directory],
        )
        for comp_key in self.comp_rows.keys():
            self._set_component_path(comp_key, found.get(comp_key, ""))
        if notify:
            if found:
                summary = "\n".join(f"• **{COMPONENT_LABELS.get(k, k)}**: `{os.path.basename(v)}`" for k, v in found.items())
                self._add_system_message(f"Auto-detected companion files:\n{summary}")
            else:
                self._add_system_message(f"No companion files auto-detected in `{self.models_directory}`.")
        return found

    def _on_res_preset_changed(self, idx: int):
        if 0 <= idx < len(self._res_presets):
            _lbl, w, h = self._res_presets[idx]
            self.img_width_spin.setValue(w)
            self.img_height_spin.setValue(h)

    def _on_select_output_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder", self.output_directory)
        if folder:
            self.output_directory = os.path.abspath(folder)
            self._settings.setValue("output_directory", self.output_directory)

    def on_load_context_files(self):
        filter_parts = [
            f"{label} ({' '.join(patterns)})"
            for label, patterns in SUPPORTED_CONTEXT_CATEGORIES
        ]
        filter_parts.append("All Files (*.*)")
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Load Context Files",
            os.path.expanduser("~"),
            ";;".join(filter_parts),
        )
        for p in paths:
            self.add_context_file(p)

    def add_context_file(self, file_path: str) -> Optional[ContextAttachment]:
        try:
            att = ContextFileLoader.load_file(file_path)
            self.context_attachments = [a for a in self.context_attachments if a.file_path != att.file_path]
            self.context_attachments.append(att)
            self._refresh_context_tray()
            return att
        except Exception as exc:
            self._add_system_message(f"⚠️ Could not load context file `{file_path}`: {exc}")
            return None

    def remove_context_file(self, file_path: str):
        self.context_attachments = [a for a in self.context_attachments if a.file_path != file_path]
        self._refresh_context_tray()

    def clear_context_files(self):
        self.context_attachments.clear()
        self._refresh_context_tray()

    def _refresh_context_tray(self):
        while self.chips_layout.count():
            item = self.chips_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        has_items = len(self.context_attachments) > 0
        self.context_tray.setVisible(has_items)
        for att in self.context_attachments:
            btn = QPushButton(f"{att.filename} ({att.summary_label}) ✕")
            btn.setObjectName("ChipButton")
            btn.setToolTip(f"{att.file_path}\nClick to remove")
            btn.clicked.connect(lambda _=False, p=att.file_path: self.remove_context_file(p))
            self.chips_layout.addWidget(btn)
        self.chips_layout.addStretch(1)

    def _append_chat_widget(self, widget: QWidget):
        count = self.chat_messages_layout.count()
        self.chat_messages_layout.insertWidget(max(0, count - 1), widget)
        self._scroll_to_bottom()

    def _create_bubble(self, obj_name: str, header_text: str, body_text: str, rich: bool = False) -> Tuple[QFrame, QLabel]:
        frame = QFrame()
        frame.setObjectName(obj_name)
        layout = QVBoxLayout(frame)
        layout.setSpacing(4)
        meta = QLabel(header_text)
        meta.setObjectName("ChatMeta")
        layout.addWidget(meta)

        body = QLabel()
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        if rich:
            body.setTextFormat(Qt.TextFormat.RichText)
            body.setText(_markdown_inline_to_html(body_text))
        else:
            body.setTextFormat(Qt.TextFormat.PlainText)
            body.setText(body_text)
        layout.addWidget(body)
        return frame, body

    def _add_system_message(self, text: str):
        frame, _ = self._create_bubble("ChatBubbleSystem", "GGUFpanel System", text, rich=True)
        self._append_chat_widget(frame)

    def _add_user_message(self, text: str):
        frame, _ = self._create_bubble("ChatBubbleUser", "You", text)
        self._append_chat_widget(frame)

    def _scroll_to_bottom(self):
        sb = self.chat_scroll.verticalScrollBar()
        sb.setValue(sb.maximum())

    def clear_chat(self):
        self.chat_history.clear()
        while self.chat_messages_layout.count() > 1:
            item = self.chat_messages_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.status_tokens_label.setText("Tokens: 0")
        self._add_welcome_message()

    def on_send(self):
        if self._is_streaming:
            self.engine.cancel_stream()
            return

        text = self.input_edit.toPlainText().strip()
        if self.app_mode == "image":
            if not text:
                return
            self.input_edit.clear()
            self._generate_image_from_prompt(text)
            return

        if not text and not self.context_attachments:
            return
        if not text and self.context_attachments:
            text = "Please analyze and summarize the attached context file(s)."

        if not self.current_model_path or not os.path.isfile(self.current_model_path):
            self._add_system_message(
                "⚠️ No GGUF model loaded yet. Click a model in the **Model Files Browser** on the left (or click **📂 Open**) first."
            )
            return

        self.input_edit.clear()
        if self.context_attachments:
            attached_names = ", ".join(a.filename for a in self.context_attachments)
            display_user = f"📎 [Context: {attached_names}]\n{text}"
        else:
            display_user = text
        self._add_user_message(display_user)

        sys_prompt = self.sys_prompt_edit.toPlainText().strip()
        model_title = self.meta_labels["Model"].text()
        frame, content_lbl = self._create_bubble(
            "ChatBubbleAssistant",
            f"Assistant ({model_title if model_title != '—' else 'Local GGUF'})",
            "⏳ Waiting for GPU inference...",
        )
        self._append_chat_widget(frame)

        self._is_streaming = True
        self.btn_send.setText("⏹ Stop")

        ngl = self.gpu_layers_slider.value()
        history_snapshot = list(self.chat_history)
        context_block = "\n\n".join(a.format_for_prompt() for a in self.context_attachments)
        image_urls = [a.image_data_url for a in self.context_attachments if a.image_data_url]
        token_count = [0]
        response_text: List[str] = []

        _LOG.info("on_send: model=%s ngl=%d prompt_len=%d", self.current_model_path, ngl, len(text))

        def finish_ui_state():
            self._is_streaming = False
            self.btn_send.setText("Generate 🎨" if self.app_mode == "image" else "Send ➤")

        def on_status(status_msg: str):
            _LOG.info("stream status: %s", status_msg)
            self._ui_call(lambda s=status_msg: self.status_gpu_label.setText(s))

        def on_token(token: str):
            response_text.append(token)
            token_count[0] += 1
            joined = "".join(response_text)
            cnt = token_count[0]
            self._ui_call(lambda j=joined, c=cnt: (
                content_lbl.setText(j),
                self.status_tokens_label.setText(f"Tokens: {c}"),
                self._scroll_to_bottom(),
            ))

        def on_done(full_reply: str):
            _LOG.info("stream done: tokens=%d reply_len=%d", token_count[0], len(full_reply))
            hist_user = f"{context_block}\n\n{text}" if context_block else text
            self.chat_history.append({"role": "user", "content": hist_user})
            self.chat_history.append({"role": "assistant", "content": full_reply})

            def _apply_done():
                if token_count[0] == 0:
                    content_lbl.setText(full_reply if full_reply else "(Model returned an empty response.)")
                finish_ui_state()
                self._scroll_to_bottom()

            self._ui_call(_apply_done)

        def on_error(err: str):
            _LOG.error("stream error: %s", err)
            msg = (
                f"⚠️ {err}\n\n"
                f"ℹ️ Inference Setup:\n"
                f"Select a .gguf model from the Model Files Browser on the left (or click Open),\n"
                f"and ensure llama-server.exe is in PATH or %LOCALAPPDATA%\\GGUFpanel\\bin\\llama."
            )

            def _apply_err():
                content_lbl.setText(msg)
                finish_ui_state()
                self._scroll_to_bottom()

            self._ui_call(_apply_err)

        self.engine.stream_completion(
            prompt=text,
            system_prompt=sys_prompt,
            history=history_snapshot,
            context_block=context_block,
            image_data_urls=image_urls,
            temperature=0.7,
            model_path=self.current_model_path,
            n_gpu_layers=ngl,
            on_status=on_status,
            on_token=on_token,
            on_done=on_done,
            on_error=on_error,
        )

    def _generate_image_from_prompt(self, prompt_text: str):
        if not self.current_model_path or not os.path.isfile(self.current_model_path):
            self._add_system_message(
                "⚠️ No diffusion model selected. Select a `.gguf` text-to-image model in the "
                "**Model Files Browser** on the left, or click **⬇ T2I Models** in the toolbar."
            )
            return

        prof = IMAGE_PROFILES.get(self.active_image_profile)
        if prof:
            missing = [
                COMPONENT_LABELS.get(k, k)
                for k in prof.required_components
                if not (self.image_components.get(k) or "").strip()
            ]
            if missing:
                self._add_system_message(
                    f"⚠️ Missing required companion file(s) for **{prof.display_name}**:\n"
                    + "\n".join(f"• {m}" for m in missing)
                    + "\n\nSet them in the **Companion Files** sidebar panel or click **⬇ T2I Models**."
                )
                return

        ref_imgs = [
            a.file_path for a in self.context_attachments
            if a.file_type == "IMAGE" and os.path.isfile(a.file_path)
        ]
        if ref_imgs:
            self._add_user_message(f"🎨 [Ref: {', '.join(os.path.basename(p) for p in ref_imgs)}]\n{prompt_text}")
        else:
            self._add_user_message(f"🎨 {prompt_text}")

        width = self.img_width_spin.value()
        height = self.img_height_spin.value()
        steps = self.img_steps_spin.value()
        cfg_scale = self.img_cfg_spin.value()
        sampler = self.img_sampler_combo.currentText() or "euler"
        seed = self.img_seed_spin.value()
        neg_prompt = self.img_neg_entry.text().strip()
        clip_on_cpu = self.chk_clip_on_cpu.isChecked()
        offload_to_cpu = self.chk_offload_cpu.isChecked()
        vae_tiling = self.chk_vae_tiling.isChecked()
        flash_attn = self.chk_flash_attn.isChecked()

        os.makedirs(self.output_directory, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(self.output_directory, f"ggufpanel_{ts}.png")

        bubble = QFrame()
        bubble.setObjectName("ChatBubbleAssistant")
        b_layout = QVBoxLayout(bubble)
        b_layout.setSpacing(6)

        model_title = os.path.basename(self.current_model_path)
        meta = QLabel(f"Image Gen ({model_title} • {width}×{height} • {steps} steps • CFG {cfg_scale:.1f})")
        meta.setObjectName("ChatMeta")
        b_layout.addWidget(meta)

        status_lbl = QLabel("⏳ Loading diffusion weights...")
        status_lbl.setWordWrap(True)
        b_layout.addWidget(status_lbl)

        pbar = QProgressBar()
        pbar.setRange(0, 100)
        pbar.setValue(0)
        pbar.setFormat("Preparing pipeline...")
        b_layout.addWidget(pbar)

        cancel_btn = QPushButton("Cancel Generation")
        cancel_btn.clicked.connect(self.engine.stop_image_generation)
        b_layout.addWidget(cancel_btn)

        self._append_chat_widget(bubble)

        def on_status(msg: str):
            self._ui_call(lambda: (self.status_gpu_label.setText(msg), status_lbl.setText(msg)))

        def on_progress(cur_step: int, tot_step: int, _line: str):
            pct = int(min(100, max(0, (cur_step * 100) / max(1, tot_step))))
            self._ui_call(lambda: (
                pbar.setValue(pct),
                pbar.setFormat(f"Sampling step {cur_step} / {tot_step} ({pct}%)"),
            ))

        def on_done(generated_path: str, elapsed_s: float, _logs: str):
            def render_result():
                status_lbl.hide()
                pbar.hide()
                cancel_btn.hide()

                img_frame = QFrame()
                img_frame.setObjectName("ImagePreviewFrame")
                if_layout = QVBoxLayout(img_frame)
                pm = QPixmap(generated_path)
                if not pm.isNull():
                    scaled = pm.scaled(520, 520, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                    img_lbl = QLabel()
                    img_lbl.setPixmap(scaled)
                    if_layout.addWidget(img_lbl)
                else:
                    if_layout.addWidget(QLabel(f"Preview unavailable: {generated_path}"))
                b_layout.addWidget(img_frame)

                info_lbl = QLabel(f"✅ Generated in {elapsed_s:.1f}s → {generated_path}")
                info_lbl.setWordWrap(True)
                info_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                info_lbl.setObjectName("ChatMeta")
                b_layout.addWidget(info_lbl)

                act_row = QHBoxLayout()
                btn_view = QPushButton("🔍 View Full Size")
                btn_view.clicked.connect(lambda: self._show_full_image_dialog(generated_path))
                act_row.addWidget(btn_view)

                btn_dir = QPushButton("📁 Open Folder")
                btn_dir.clicked.connect(lambda: self._open_path_in_desktop(os.path.dirname(generated_path)))
                act_row.addWidget(btn_dir)

                btn_save = QPushButton("💾 Save As...")
                btn_save.clicked.connect(lambda: self._save_image_as(generated_path))
                act_row.addWidget(btn_save)

                btn_ref = QPushButton("🖼️ Use as Reference")
                btn_ref.clicked.connect(lambda: self.add_context_file(generated_path))
                act_row.addWidget(btn_ref)
                act_row.addStretch(1)
                b_layout.addLayout(act_row)
                self._scroll_to_bottom()

            self._ui_call(render_result)

        def on_error(err: str):
            def show_err():
                pbar.hide()
                cancel_btn.hide()
                status_lbl.setText(f"⚠️ {err}")
                self._scroll_to_bottom()

            self._ui_call(show_err)

        active_components = dict(self.image_components)
        if prof:
            allowed_keys = set(prof.required_components) | set(prof.optional_components)
            active_components = {k: v for k, v in active_components.items() if k in allowed_keys and (v or "").strip()}

        self.engine.generate_image(
            model_path=self.current_model_path,
            profile_id=self.active_image_profile,
            prompt=prompt_text,
            output_path=out_path,
            components=active_components,
            negative_prompt=neg_prompt,
            width=width,
            height=height,
            steps=steps,
            cfg_scale=cfg_scale,
            sampler=sampler,
            seed=seed,
            clip_on_cpu=clip_on_cpu,
            offload_to_cpu=offload_to_cpu,
            vae_tiling=vae_tiling,
            flash_attn=flash_attn,
            sigmas=prof.default_sigmas if prof else "",
            flow_shift=prof.default_flow_shift if prof else None,
            ref_images=ref_imgs if (prof and prof.supports_reference_edit) else None,
            init_image=ref_imgs[0] if (ref_imgs and not (prof and prof.supports_reference_edit)) else "",
            on_status=on_status,
            on_progress=on_progress,
            on_done=on_done,
            on_error=on_error,
        )

    @staticmethod
    def validate_download_target(models_dir: str, subdir: str, filename: str, url: str) -> str:
        """
        Validate a model download specification to prevent path traversal and
        restrict downloads strictly to HTTPS URLs inside models_dir.
        """
        for val_name, val in (("models_dir", models_dir), ("subdir", subdir), ("filename", filename), ("url", url)):
            if not val or not isinstance(val, str) or "\x00" in val:
                raise ValueError(f"Invalid {val_name} in download specification.")

        if any(c in url for c in ("\r", "\n", " ")):
            raise ValueError("Invalid characters in download URL.")
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError(f"Refusing non-HTTPS model download URL: {url}")

        if (
            "/" in filename
            or "\\" in filename
            or filename in (".", "..")
            or ".." in filename
            or filename.startswith(".")
        ):
            raise ValueError(f"Unsafe download filename: {filename}")

        norm_subdir = os.path.normpath(subdir)
        if norm_subdir.startswith("..") or os.path.isabs(norm_subdir) or ".." in norm_subdir.split(os.sep):
            raise ValueError(f"Unsafe download subdirectory: {subdir}")

        real_models = os.path.realpath(os.path.abspath(models_dir))
        dest_dir = os.path.realpath(os.path.join(real_models, norm_subdir))
        if os.path.commonpath([real_models, dest_dir]) != real_models:
            raise ValueError(f"Download directory escapes models root: {subdir}")

        dest_path = os.path.join(dest_dir, filename)
        if os.path.commonpath([real_models, os.path.abspath(dest_path)]) != real_models:
            raise ValueError(f"Download target escapes models root: {filename}")
        return dest_path

    @staticmethod
    def atomic_copy_image(src_path: str, dst_path: str) -> str:
        """Atomically copy a generated image to dst_path, preserving existing permissions."""
        if not src_path or not dst_path or "\x00" in str(src_path) or "\x00" in str(dst_path):
            raise ValueError("Invalid source or destination image path.")
        abs_src = os.path.abspath(src_path)
        abs_dst = os.path.abspath(dst_path)
        if not os.path.exists(abs_src) or not stat.S_ISREG(os.stat(abs_src).st_mode):
            raise ValueError(f"Source image is not a regular file: {abs_src}")

        existing_mode = None
        if os.path.exists(abs_dst):
            st_dst = os.stat(abs_dst)
            if stat.S_ISDIR(st_dst.st_mode):
                raise IsADirectoryError(f"Cannot overwrite directory: {abs_dst}")
            if not stat.S_ISREG(st_dst.st_mode):
                raise ValueError(f"Refusing to overwrite non-regular file: {abs_dst}")
            existing_mode = stat.S_IMODE(st_dst.st_mode) & 0o777

        parent_dir = os.path.dirname(abs_dst) or "."
        fd, tmp_path = tempfile.mkstemp(
            prefix=".ggufpanel_img_",
            suffix=os.path.splitext(abs_dst)[1] or ".png",
            dir=parent_dir,
        )
        os.close(fd)
        try:
            shutil.copyfile(abs_src, tmp_path)
            os.chmod(tmp_path, existing_mode if existing_mode is not None else 0o644)
            os.replace(tmp_path, abs_dst)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except OSError:
                pass
            raise
        return abs_dst

    def _open_path_in_desktop(self, path: str):
        try:
            if not path or "\x00" in str(path):
                raise ValueError("Invalid path.")
            abs_path = os.path.abspath(path)
            if not os.path.isfile(abs_path):
                os.makedirs(abs_path, exist_ok=True)
            os.startfile(abs_path)
        except Exception as exc:
            self._add_system_message(f"⚠️ Could not open path `{path}`: {exc}")

    def _show_full_image_dialog(self, image_path: str):
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Generated Image — {os.path.basename(image_path)}")
        dlg.resize(860, 860)
        apply_windows11_dark_titlebar(int(dlg.winId()))
        layout = QVBoxLayout(dlg)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        lbl = QLabel()
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pm = QPixmap(image_path)
        if not pm.isNull():
            lbl.setPixmap(pm)
        else:
            lbl.setText(f"Unable to display {image_path}")
        sc.setWidget(lbl)
        layout.addWidget(sc, 1)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(dlg.reject)
        layout.addWidget(btns)
        dlg.exec()

    def _save_image_as(self, src_path: str):
        dst, _ = QFileDialog.getSaveFileName(
            self,
            "Save Generated Image As",
            os.path.join(self.output_directory, os.path.basename(src_path)),
            "PNG Image (*.png);;All Files (*.*)",
        )
        if dst:
            try:
                saved = self.atomic_copy_image(src_path, dst)
                self._add_system_message(f"💾 Saved image to `{saved}`")
            except Exception as exc:
                self._add_system_message(f"⚠️ Save failed: {exc}")

    def on_show_t2i_setup_dialog(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Recommended GGUF Text-to-Image Models")
        dlg.resize(800, 640)
        apply_windows11_dark_titlebar(int(dlg.winId()))
        layout = QVBoxLayout(dlg)
        layout.setSpacing(10)

        sd_cli_path = self.engine.find_sd_cli()
        hdr = QLabel(
            f"<b>Models Dir:</b> {self.models_directory}<br>"
            f"<b>Diffusion Engine (sd-cli):</b> "
            + (f"<span style='color:#4ade80'>Ready ({sd_cli_path})</span>"
               if sd_cli_path else "<span style='color:#fbbf24'>Not found in PATH or GGUFpanel\\bin</span>")
        )
        hdr.setWordWrap(True)
        layout.addWidget(hdr)

        sc = QScrollArea()
        sc.setWidgetResizable(True)
        cards_w = QWidget()
        cards_l = QVBoxLayout(cards_w)
        cards_l.setSpacing(10)

        progress_bar = QProgressBar()
        progress_bar.setRange(0, 100)
        progress_bar.setValue(0)
        progress_bar.setFormat("Idle — Click Download on any model to fetch GGUF + companions")

        status_widgets: List[Tuple[str, str, QLabel]] = []
        active_download = [False]

        def resolve_local_file(subdir: str, filename: str) -> str:
            cand = os.path.join(self.models_directory, subdir, filename)
            if os.path.isfile(cand):
                return cand
            if os.path.isdir(self.models_directory):
                for root, _dirs, files in os.walk(self.models_directory):
                    if filename in files:
                        return os.path.join(root, filename)
            return ""

        def refresh_statuses():
            for subdir, fname, lbl in status_widgets:
                if resolve_local_file(subdir, fname):
                    lbl.setText("<span style='color:#4ade80'><b>✓ Installed</b></span>")
                else:
                    lbl.setText("<span style='color:#fbbf24'>⬇ Missing</span>")

        def download_files_seq(files_to_get: List[Dict[str, str]]):
            if active_download[0]:
                return
            active_download[0] = True

            def worker():
                try:
                    last_diff_path = ""
                    for idx, fspec in enumerate(files_to_get, 1):
                        fname = fspec["filename"]
                        subdir = fspec["subdir"]
                        url = fspec["url"]
                        existing = resolve_local_file(subdir, fname)
                        if existing:
                            if fspec["role"] == "diffusion":
                                last_diff_path = existing
                            continue
                        dest = self.validate_download_target(self.models_directory, subdir, fname, url)
                        os.makedirs(os.path.dirname(dest), exist_ok=True)
                        part = dest + ".part"
                        self._ui_call(lambda i=idx, fn=fname: (
                            progress_bar.setValue(0),
                            progress_bar.setFormat(f"[{i}/{len(files_to_get)}] Downloading {fn}..."),
                        ))
                        try:
                            req = urllib.request.Request(url, headers={"User-Agent": "GGUFpanel/2.1"})
                            with urllib.request.urlopen(req, timeout=60) as resp:
                                total = int(resp.headers.get("Content-Length") or 0)
                                done = 0
                                with open(part, "wb") as out_f:
                                    while True:
                                        chunk = resp.read(1024 * 256)
                                        if not chunk:
                                            break
                                        out_f.write(chunk)
                                        done += len(chunk)
                                        if total > 0:
                                            pct = int(min(100, (done * 100) / total))
                                            mb_d = done / (1024 ** 2)
                                            mb_t = total / (1024 ** 2)
                                            self._ui_call(lambda p=pct, i=idx, fn=fname, d=mb_d, t=mb_t: (
                                                progress_bar.setValue(p),
                                                progress_bar.setFormat(f"[{i}/{len(files_to_get)}] {fn}: {d:.1f} / {t:.1f} MB ({p}%)"),
                                            ))
                            os.replace(part, dest)
                        except Exception:
                            try:
                                if os.path.exists(part):
                                    os.unlink(part)
                            except OSError:
                                pass
                            raise
                        if fspec["role"] == "diffusion":
                            last_diff_path = dest
                        self._ui_call(lambda: (refresh_statuses(), self.refresh_model_browser()))

                    self._ui_call(lambda: (
                        progress_bar.setValue(100),
                        progress_bar.setFormat("✅ Download complete! Models ready in GGUFpanel."),
                    ))
                    if last_diff_path and os.path.isfile(last_diff_path):
                        self._ui_call(lambda p=last_diff_path: self.load_model(p))
                except Exception as exc:
                    self._ui_call(lambda e=str(exc): progress_bar.setFormat(f"⚠️ Download error: {e}"))
                finally:
                    active_download[0] = False

            threading.Thread(target=worker, daemon=True).start()

        for rec in RECOMMENDED_T2I_MODELS:
            card = QFrame()
            card.setObjectName("MetaCard")
            cl = QVBoxLayout(card)
            top = QHBoxLayout()
            title = QLabel(f"<b>#{rec['rank']}. {rec['name']}</b> — <span style='color:#38bdf8'>{rec['tagline']}</span>")
            top.addWidget(title, 1)
            dl_btn = QPushButton("⬇ Download Pack")
            dl_btn.clicked.connect(lambda _=False, fs=list(rec["files"]): download_files_seq(fs))
            top.addWidget(dl_btn)
            cl.addLayout(top)

            desc = QLabel(str(rec["summary"]))
            desc.setWordWrap(True)
            cl.addWidget(desc)

            spec = QLabel(
                f"<span style='color:#94a3b8'><b>VRAM:</b> {rec['vram_estimate']}  |  "
                f"<b>Defaults:</b> {rec['steps']} steps, CFG {rec['cfg']}, {rec['sampler']}</span>"
            )
            cl.addWidget(spec)

            for fspec in rec["files"]:
                frow = QHBoxLayout()
                rb = QLabel(fspec["role"].upper())
                rb.setObjectName("FormatBadge")
                frow.addWidget(rb)
                fn_lbl = QLabel(f"{fspec['filename']} ({fspec['size_label']})")
                frow.addWidget(fn_lbl, 1)
                st_lbl = QLabel()
                frow.addWidget(st_lbl)
                status_widgets.append((fspec["subdir"], fspec["filename"], st_lbl))
                one_btn = QPushButton("Get")
                one_btn.clicked.connect(lambda _=False, fs=[fspec]: download_files_seq(fs))
                frow.addWidget(one_btn)
                cl.addLayout(frow)

            cards_l.addWidget(card)

        cards_l.addStretch(1)
        sc.setWidget(cards_w)
        layout.addWidget(sc, 1)
        layout.addWidget(progress_bar)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(dlg.reject)
        layout.addWidget(btns)

        refresh_statuses()
        dlg.exec()


def main():
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("kyledeanml.GGUFpanel.Win11.2.1")
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName("GGUFpanel")
    app.setOrganizationName("kyledeanml")
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_NEON_QSS)

    ico = resource_path("ggufpanel.ico")
    if os.path.isfile(ico):
        app.setWindowIcon(QIcon(ico))

    smoke_model = None
    smoke_out = None
    args = sys.argv[1:]
    if "--smoke-test" in args:
        idx = args.index("--smoke-test")
        if idx + 1 < len(args):
            smoke_model = args[idx + 1]
        if idx + 2 < len(args):
            smoke_out = args[idx + 2]
        initial_file = smoke_model
    else:
        initial_file = args[0] if args and os.path.isfile(args[0]) else None

    win = GGUFpanelWindow(initial_file=initial_file)
    win.show()

    if smoke_model:
        result_code = [1]
        smoke_sent = [False]

        def run_smoke_send():
            smoke_sent[0] = True
            win.input_edit.setPlainText("Reply with exactly: GGUFPANEL_OK")
            win.on_send()

        def check_smoke_done():
            if not smoke_sent[0]:
                return
            cnt = win.chat_messages_layout.count()
            bubble_text = ""
            if cnt >= 2:
                w = win.chat_messages_layout.itemAt(cnt - 2).widget()
                if w:
                    lbls = w.findChildren(QLabel)
                    if lbls:
                        bubble_text = lbls[-1].text()
            if not win._is_streaming and bubble_text and not bubble_text.startswith("⏳"):
                ok = (not bubble_text.startswith("⚠️")) and (win.status_tokens_label.text() != "Tokens: 0")
                result_code[0] = 0 if ok else 2
                summary_text = (
                    f"MODEL={os.path.basename(smoke_model)}\n"
                    f"STATUS={win.status_gpu_label.text()}\n"
                    f"TOKENS={win.status_tokens_label.text()}\n"
                    f"OK={ok}\n"
                    f"REPLY={bubble_text[:300]}\n"
                )
                _LOG.info("SMOKE RESULT:\n%s", summary_text)
                if smoke_out:
                    with open(smoke_out, "w", encoding="utf-8") as sf:
                        sf.write(summary_text)
                win.engine.stop_all()
                app.exit(result_code[0])

        def on_smoke_timeout():
            if smoke_out:
                with open(smoke_out, "w", encoding="utf-8") as sf:
                    sf.write(f"MODEL={os.path.basename(smoke_model)}\nOK=False\nERROR=TIMEOUT\nSTATUS={win.status_gpu_label.text()}\n")
            win.engine.stop_all()
            app.exit(3)

        QTimer.singleShot(800, run_smoke_send)
        poll_timer = QTimer(win)
        poll_timer.timeout.connect(check_smoke_done)
        poll_timer.start(500)
        QTimer.singleShot(45000, on_smoke_timeout)
        rc = app.exec()
        sys.exit(rc)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
