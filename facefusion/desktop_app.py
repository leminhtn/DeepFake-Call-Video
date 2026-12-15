import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
import winsound
from pathlib import Path
from typing import List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)


def bootstrap_offline_environment() -> None:
	"""Configure bundled runtime, FFmpeg, and NVIDIA CUDA DLL paths before importing AI libraries."""
	for var in ('PYTHONPATH', 'PYTHONHOME', 'QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH', 'QML2_IMPORT_PATH'):
		os.environ.pop(var, None)
	os.environ['PYTHONNOUSERSITE'] = '1'
	os.environ['PYTHONUTF8'] = '1'
	os.environ['PYTHONUNBUFFERED'] = '1'

	path_entries: List[str] = []

	for bundled_dir in (BASE_DIR / 'runtime', BASE_DIR / 'bin'):
		if bundled_dir.is_dir():
			path_entries.append(str(bundled_dir))
			if hasattr(os, 'add_dll_directory'):
				try:
					os.add_dll_directory(str(bundled_dir))
				except OSError:
					pass

	nvidia_root = BASE_DIR / '.venv' / 'Lib' / 'site-packages' / 'nvidia'
	if nvidia_root.is_dir():
		for pkg_dir in nvidia_root.iterdir():
			bin_dir = pkg_dir / 'bin'
			if bin_dir.is_dir():
				path_entries.append(str(bin_dir))
				if hasattr(os, 'add_dll_directory'):
					try:
						os.add_dll_directory(str(bin_dir))
					except OSError:
						pass

	if path_entries:
		os.environ['PATH'] = os.pathsep.join(path_entries) + os.pathsep + os.environ.get('PATH', '')

	os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'


bootstrap_offline_environment()

import cv2
import numpy as np
import onnxruntime as ort
from PySide6.QtCore import QPoint, QProcess, QRect, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QFont, QIcon, QImage, QPainter, QPen, QPixmap, QValidator
from PySide6.QtWidgets import (
	QApplication,
	QCheckBox,
	QComboBox,
	QDialog,
	QFileDialog,
	QFrame,
	QHBoxLayout,
	QLabel,
	QLineEdit,
	QMainWindow,
	QMessageBox,
	QPlainTextEdit,
	QProgressBar,
	QPushButton,
	QScrollArea,
	QSlider,
	QSpinBox,
	QStackedWidget,
	QVBoxLayout,
	QWidget,
)


FLUENT_DARK_QSS = """
QMainWindow, QDialog, QWidget#RootWidget {
	background-color: #0A0D14;
	color: #F8FAFC;
	font-family: "Segoe UI", sans-serif;
	font-size: 13px;
}
QLabel {
	color: #F8FAFC;
}
QFrame#Sidebar {
	background-color: #0F141F;
	border-right: 1px solid #1E293B;
}
QLabel#AppTitle {
	font-size: 14px;
	font-weight: 700;
	color: #FFFFFF;
}
QLabel#AppSubtitle {
	font-size: 11px;
	color: #A3E635;
	font-weight: 600;
}
QPushButton.NavBtn {
	background-color: transparent;
	color: #CBD5E1;
	border: 1px solid transparent;
	border-radius: 10px;
	padding: 11px 14px;
	text-align: left;
	font-size: 13px;
	font-weight: 600;
}
QPushButton.NavBtn:hover {
	background-color: #162032;
	color: #00D4FF;
}
QPushButton.NavBtn:checked {
	background-color: #132238;
	color: #00D4FF;
	border: 1px solid #00D4FF;
	border-left: 4px solid #A3E635;
}
QFrame.Card {
	background-color: #121826;
	border: 1px solid #223047;
	border-radius: 12px;
}
QLabel.SectionTitle {
	font-size: 14px;
	font-weight: 700;
	color: #00D4FF;
}
QLabel.Muted {
	color: #94A3B8;
	font-size: 12px;
}
QLabel#PreviewBox {
	background-color: #0B0F18;
	border: 1px dashed #2A3B57;
	border-radius: 10px;
	color: #94A3B8;
}
QPushButton.PrimaryBtn {
	background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FF6B00, stop:1 #FF8C1A);
	color: #FFFFFF;
	border: none;
	border-radius: 8px;
	padding: 8px 16px;
	min-height: 20px;
	font-weight: 700;
}
QPushButton.PrimaryBtn:hover {
	background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FF7E1A, stop:1 #FFA033);
}
QPushButton.PrimaryBtn:disabled {
	background-color: #3B2314;
	color: #78716C;
}
QPushButton.DangerBtn {
	background-color: #DC2626;
	color: #FFFFFF;
	border: none;
	border-radius: 8px;
	padding: 8px 14px;
	min-height: 20px;
	font-weight: 600;
}
QPushButton.DangerBtn:hover {
	background-color: #B91C1C;
}
QPushButton.DangerBtn:disabled {
	background-color: #3F171A;
	color: #6B7280;
}
QPushButton.SecondaryBtn {
	background-color: #1A2333;
	color: #E2E8F0;
	border: 1px solid #2C3D59;
	border-radius: 8px;
	padding: 6px 12px;
	min-height: 20px;
	font-weight: 600;
}
QPushButton.SecondaryBtn:hover {
	background-color: #223047;
	border-color: #00D4FF;
	color: #FFFFFF;
}
QLineEdit, QComboBox, QSpinBox {
	background-color: #0B0F18;
	color: #F8FAFC;
	border: 1px solid #26354D;
	border-radius: 8px;
	padding: 6px 10px;
	min-height: 20px;
}
QSpinBox:disabled {
	background-color: #090C13;
	color: #64748B;
	border-color: #1E293B;
}
QSpinBox::up-button, QSpinBox::down-button {
	width: 20px;
	background-color: #151E2E;
	border-left: 1px solid #26354D;
}
QSpinBox::up-button {
	subcontrol-origin: border;
	subcontrol-position: top right;
	border-top-right-radius: 7px;
}
QSpinBox::down-button {
	subcontrol-origin: border;
	subcontrol-position: bottom right;
	border-bottom-right-radius: 7px;
	border-top: 1px solid #26354D;
}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {
	background-color: #223047;
}
QSpinBox::up-arrow {
	width: 0px;
	height: 0px;
	border-left: 4px solid transparent;
	border-right: 4px solid transparent;
	border-bottom: 5px solid #00D4FF;
}
QSpinBox::down-arrow {
	width: 0px;
	height: 0px;
	border-left: 4px solid transparent;
	border-right: 4px solid transparent;
	border-top: 5px solid #00D4FF;
}
QScrollArea {
	background-color: transparent;
	border: none;
}
QScrollBar:vertical {
	background: #0A0D14;
	width: 8px;
	margin: 0px;
}
QScrollBar::handle:vertical {
	background: #26354D;
	min-height: 28px;
	border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
	background: #00D4FF;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
	height: 0px;
}
QScrollBar:horizontal {
	background: #0A0D14;
	height: 8px;
	margin: 0px;
}
QScrollBar::handle:horizontal {
	background: #26354D;
	min-width: 28px;
	border-radius: 4px;
}
QScrollBar::handle:horizontal:hover {
	background: #00D4FF;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
	width: 0px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {
	border-color: #00D4FF;
}
QComboBox {
	padding-right: 26px;
}
QComboBox::drop-down {
	subcontrol-origin: padding;
	subcontrol-position: top right;
	width: 24px;
	border-left: 1px solid #26354D;
	border-top-right-radius: 8px;
	border-bottom-right-radius: 8px;
	background-color: #151E2E;
}
QComboBox::down-arrow {
	width: 0px;
	height: 0px;
	border-left: 5px solid transparent;
	border-right: 5px solid transparent;
	border-top: 6px solid #00D4FF;
}
QComboBox QAbstractItemView {
	background-color: #121826;
	color: #F8FAFC;
	border: 1px solid #00D4FF;
	selection-background-color: #FF6B00;
	selection-color: #FFFFFF;
	outline: none;
	padding: 4px;
}
QPlainTextEdit {
	background-color: #080B11;
	color: #CBD5E1;
	border: 1px solid #1E293B;
	border-radius: 8px;
	font-family: "Consolas", monospace;
	font-size: 12px;
}
QProgressBar {
	background-color: #0B0F18;
	border: 1px solid #1E293B;
	border-radius: 5px;
	height: 10px;
}
QProgressBar::chunk {
	background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FF6B00, stop:0.5 #A3E635, stop:1 #00D4FF);
	border-radius: 4px;
}
QPushButton.PresetBtn {
	background-color: #0E1420;
	color: #94A3B8;
	border: 1px solid #26354D;
	border-radius: 8px;
	padding: 7px 14px;
	font-weight: 600;
	font-size: 12px;
}
QPushButton.PresetBtn:hover {
	background-color: #182336;
	color: #00D4FF;
	border-color: #00D4FF;
}
QPushButton.PresetBtn:checked {
	background-color: #122B3A;
	color: #A3E635;
	border: 1px solid #A3E635;
}
QCheckBox {
	spacing: 8px;
	color: #E2E8F0;
	font-weight: 500;
}
QCheckBox::indicator {
	width: 16px;
	height: 16px;
	border-radius: 4px;
	border: 1px solid #334155;
	background-color: #0B0F18;
}
QCheckBox::indicator:checked {
	background-color: #A3E635;
	border-color: #A3E635;
}
QSlider::groove:horizontal {
	height: 6px;
	background: #1E293B;
	border-radius: 3px;
}
QSlider::handle:horizontal {
	background: #00D4FF;
	width: 16px;
	height: 16px;
	margin: -5px 0;
	border-radius: 8px;
}
"""


def detect_hardware_capabilities() -> Tuple[str, str]:
	"""Detect whether CUDA GPU is genuinely usable, otherwise fall back to CPU."""
	available = ort.get_available_providers()
	if 'CUDAExecutionProvider' in available:
		try:
			import onnx
			from onnx import TensorProto, helper

			x = helper.make_tensor_value_info('X', TensorProto.FLOAT, [1, 2])
			y = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [1, 2])
			node = helper.make_node('Identity', ['X'], ['Y'])
			graph = helper.make_graph([node], 'probe', [x], [y])
			model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
			model.ir_version = 10
			sess = ort.InferenceSession(model.SerializeToString(), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
			has_cuda = 'CUDAExecutionProvider' in sess.get_providers()
			del sess
			if has_cuda:
				gpu_name = 'NVIDIA CUDA GPU'
				try:
					res = subprocess.run(
						['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
						capture_output=True,
						text=True,
						timeout=3,
						creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
					)
					if res.returncode == 0 and res.stdout.strip():
						gpu_name = res.stdout.strip().splitlines()[0]
				except Exception:
					pass
				return 'cuda', gpu_name
		except Exception:
			pass

	if 'DmlExecutionProvider' in available:
		return 'directml', 'DirectML GPU (Windows)'

	return 'cpu', 'CPU (Tương thích mọi máy)'


def cv_frame_to_pixmap(frame_bgr, max_w: int, max_h: int) -> QPixmap:
	rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
	h, w, ch = rgb.shape
	qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
	return QPixmap.fromImage(qimg).scaled(
		max_w,
		max_h,
		Qt.AspectRatioMode.KeepAspectRatio,
		Qt.TransformationMode.SmoothTransformation,
	)


def cv2_imread_unicode(path: str):
	try:
		data = np.fromfile(path, dtype=np.uint8)
		if data.size == 0:
			return None
		return cv2.imdecode(data, cv2.IMREAD_COLOR)
	except Exception:
		return None


def load_media_thumbnail(path: str, max_w: int, max_h: int) -> Optional[QPixmap]:
	if not path or not os.path.isfile(path):
		return None
	ext = Path(path).suffix.lower()
	if ext in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}:
		img = cv2_imread_unicode(path)
		if img is not None:
			return cv_frame_to_pixmap(img, max_w, max_h)
	else:
		cap = cv2.VideoCapture(path)
		ok, frame = cap.read()
		cap.release()
		if ok and frame is not None:
			return cv_frame_to_pixmap(frame, max_w, max_h)
	return None


class RegionSelectCanvas(QLabel):
	regions_changed = Signal(list)
	selection_changed = Signal(int)

	def __init__(self, pixmap: QPixmap, initial_boxes: List[Tuple[float, float, float, float]]) -> None:
		super().__init__()
		self.setPixmap(pixmap)
		self.setFixedSize(pixmap.size())
		self.setCursor(Qt.CursorShape.CrossCursor)
		self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
		self._dragging = False
		self._start_pt = QPoint()
		self._end_pt = QPoint()
		self._boxes: List[Tuple[float, float, float, float]] = list(initial_boxes)
		self._selected_idx: int = -1

	def _box_to_rect(self, box: Tuple[float, float, float, float]) -> QRect:
		w, h = max(1, self.width()), max(1, self.height())
		return QRect(
			int(round(box[0] * w)),
			int(round(box[1] * h)),
			int(round(box[2] * w)),
			int(round(box[3] * h)),
		)

	@staticmethod
	def _close_btn_rect(rect: QRect) -> QRect:
		sz = 18
		return QRect(max(rect.left(), rect.right() - sz), rect.top(), sz, sz)

	def _rect_to_box(self, rect: QRect) -> Tuple[float, float, float, float]:
		r = rect.normalized()
		w, h = max(1, self.width()), max(1, self.height())
		x = max(0.0, min(r.left() / w, 0.98))
		y = max(0.0, min(r.top() / h, 0.98))
		bw = max(0.02, min(r.width() / w, 1.0 - x))
		bh = max(0.02, min(r.height() / h, 1.0 - y))
		return (round(x, 4), round(y, 4), round(bw, 4), round(bh, 4))

	def add_norm_box(self, box: Tuple[float, float, float, float]) -> None:
		self._boxes.append(box)
		self._selected_idx = len(self._boxes) - 1
		self.regions_changed.emit(list(self._boxes))
		self.selection_changed.emit(self._selected_idx)
		self.update()

	def remove_selected_box(self) -> None:
		if 0 <= self._selected_idx < len(self._boxes):
			self._boxes.pop(self._selected_idx)
			self._selected_idx = min(self._selected_idx, len(self._boxes) - 1)
			self.regions_changed.emit(list(self._boxes))
			self.selection_changed.emit(self._selected_idx)
			self.update()
		elif self._boxes:
			self.remove_last_box()

	def remove_last_box(self) -> None:
		if self._boxes:
			self._boxes.pop()
			self._selected_idx = min(self._selected_idx, len(self._boxes) - 1)
			self.regions_changed.emit(list(self._boxes))
			self.selection_changed.emit(self._selected_idx)
			self.update()

	def clear_boxes(self) -> None:
		self._boxes.clear()
		self._selected_idx = -1
		self.regions_changed.emit([])
		self.selection_changed.emit(-1)
		self.update()

	def get_norm_boxes(self) -> List[Tuple[float, float, float, float]]:
		return list(self._boxes)

	def keyPressEvent(self, event) -> None:
		if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
			self.remove_selected_box()
			return
		super().keyPressEvent(event)

	def mousePressEvent(self, event) -> None:
		self.setFocus()
		pt = event.position().toPoint()
		if event.button() == Qt.MouseButton.LeftButton:
			# 1. Click on red '×' button of any box -> delete that box immediately
			for idx in range(len(self._boxes) - 1, -1, -1):
				r = self._box_to_rect(self._boxes[idx])
				if self._close_btn_rect(r).contains(pt):
					self._boxes.pop(idx)
					self._selected_idx = min(self._selected_idx, len(self._boxes) - 1)
					self.regions_changed.emit(list(self._boxes))
					self.selection_changed.emit(self._selected_idx)
					self.update()
					return
			# 2. Start drawing (or selecting if click without drag)
			self._dragging = True
			self._start_pt = pt
			self._end_pt = pt
			self.update()
		elif event.button() == Qt.MouseButton.RightButton:
			for idx in range(len(self._boxes) - 1, -1, -1):
				if self._box_to_rect(self._boxes[idx]).contains(pt):
					self._boxes.pop(idx)
					self._selected_idx = min(self._selected_idx, len(self._boxes) - 1)
					self.regions_changed.emit(list(self._boxes))
					self.selection_changed.emit(self._selected_idx)
					self.update()
					break

	def mouseMoveEvent(self, event) -> None:
		if self._dragging:
			pt = event.position().toPoint()
			pt.setX(max(0, min(pt.x(), self.width() - 1)))
			pt.setY(max(0, min(pt.y(), self.height() - 1)))
			self._end_pt = pt
			self.update()

	def mouseReleaseEvent(self, event) -> None:
		if event.button() == Qt.MouseButton.LeftButton and self._dragging:
			self._dragging = False
			rect = QRect(self._start_pt, self._end_pt).normalized()
			if rect.width() >= 8 and rect.height() >= 8:
				self._boxes.append(self._rect_to_box(rect))
				self._selected_idx = len(self._boxes) - 1
				self.regions_changed.emit(list(self._boxes))
				self.selection_changed.emit(self._selected_idx)
			else:
				# Simple click without drag -> select the clicked region
				pt = event.position().toPoint()
				hit = -1
				for idx in range(len(self._boxes) - 1, -1, -1):
					if self._box_to_rect(self._boxes[idx]).contains(pt):
						hit = idx
						break
				self._selected_idx = hit
				self.selection_changed.emit(self._selected_idx)
			self.update()

	def paintEvent(self, event) -> None:
		super().paintEvent(event)
		painter = QPainter(self)
		painter.setFont(QFont('Segoe UI', 9, QFont.Weight.Bold))
		for idx, box in enumerate(self._boxes):
			r = self._box_to_rect(box)
			is_sel = idx == self._selected_idx
			if is_sel:
				painter.fillRect(r, QColor(255, 107, 0, 70))
				painter.setPen(QPen(QColor(255, 107, 0), 2, Qt.PenStyle.SolidLine))
			else:
				painter.fillRect(r, QColor(0, 212, 255, 50))
				painter.setPen(QPen(QColor(0, 212, 255), 2, Qt.PenStyle.DashLine))
			painter.drawRect(r)
			painter.drawText(r.left() + 5, r.top() + 14, f'#{idx + 1}')

			# Draw red '×' delete button at top-right corner of each box
			xbtn = self._close_btn_rect(r)
			painter.fillRect(xbtn, QColor(220, 38, 38, 225))
			painter.setPen(QPen(QColor(255, 255, 255), 1))
			painter.drawText(xbtn, Qt.AlignmentFlag.AlignCenter, '×')

		if self._dragging:
			cur_r = QRect(self._start_pt, self._end_pt).normalized()
			if cur_r.width() > 4 and cur_r.height() > 4:
				painter.fillRect(cur_r, QColor(163, 230, 53, 55))
				painter.setPen(QPen(QColor(163, 230, 53), 2, Qt.PenStyle.DashLine))
				painter.drawRect(cur_r)
		painter.end()


class SignedPercentSpinBox(QSpinBox):
	"""SpinBox allowing direct numeric typing like +10%, -5%, 50%, 0% without prefix typing friction."""

	def __init__(self, parent: Optional[QWidget] = None) -> None:
		super().__init__(parent)
		self.setRange(-50, 100)
		self.setSingleStep(5)
		self.setValue(0)
		self.setSuffix('%')
		self.setAlignment(Qt.AlignmentFlag.AlignCenter)
		self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

	def textFromValue(self, value: int) -> str:
		return f'+{value}' if value > 0 else str(value)

	def valueFromText(self, text: str) -> int:
		s = text.replace('%', '').strip()
		if not s or s in ('+', '-'):
			return 0
		try:
			return max(self.minimum(), min(self.maximum(), int(s)))
		except ValueError:
			return 0

	def validate(self, text: str, pos: int):
		s = text.replace('%', '').strip()
		if s in ('', '+', '-'):
			return (QValidator.State.Intermediate, text, pos)
		if re.fullmatch(r'[+-]?\d+', s):
			val = int(s)
			if self.minimum() <= val <= self.maximum():
				return (QValidator.State.Acceptable, text, pos)
			if -100 < val < 200:
				return (QValidator.State.Intermediate, text, pos)
		return (QValidator.State.Invalid, text, pos)

	def wheelEvent(self, event) -> None:
		if self.hasFocus():
			super().wheelEvent(event)
		else:
			event.ignore()


class DropMediaLabel(QLabel):
	file_dropped = Signal(str)

	def __init__(self, text: str, allowed_exts: set, objectName: str = 'PreviewBox') -> None:
		super().__init__(text)
		self.setObjectName(objectName)
		self.allowed_exts = allowed_exts
		self.setAcceptDrops(True)

	def dragEnterEvent(self, event: QDragEnterEvent) -> None:
		if event.mimeData().hasUrls():
			for url in event.mimeData().urls():
				if Path(url.toLocalFile()).suffix.lower() in self.allowed_exts:
					event.acceptProposedAction()
					return
		event.ignore()

	def dropEvent(self, event: QDropEvent) -> None:
		for url in event.mimeData().urls():
			local = url.toLocalFile()
			if os.path.isfile(local) and Path(local).suffix.lower() in self.allowed_exts:
				self.file_dropped.emit(local)
				return


class PreviewFrameWorker(QThread):
	preview_ready = Signal(QPixmap)
	error_occurred = Signal(str)

	def __init__(
		self,
		source_path: str,
		target_path: str,
		use_enhancer: bool,
		clean_mask: bool,
		pixel_boost: str,
		provider: str,
	) -> None:
		super().__init__()
		self.source_path = source_path
		self.target_path = target_path
		self.use_enhancer = use_enhancer
		self.clean_mask = clean_mask
		self.pixel_boost = pixel_boost
		self.provider = provider

	def run(self) -> None:
		try:
			ext = Path(self.target_path).suffix.lower()
			if ext in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}:
				frame = cv2_imread_unicode(self.target_path)
			else:
				cap = cv2.VideoCapture(self.target_path)
				total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
				if total > 10:
					cap.set(cv2.CAP_PROP_POS_FRAMES, min(total // 4, 30))
				ok, frame = cap.read()
				cap.release()
				if not ok:
					frame = None

			if frame is None:
				self.error_occurred.emit('Không đọc được khung hình từ tệp đích.')
				return

			from facefusion import state_manager
			from facefusion.args import apply_args
			from facefusion.program import create_program
			from facefusion.streamer import process_stream_frame
			from facefusion.vision import read_static_images

			program = create_program()
			default_args = vars(program.parse_args(['run']))
			apply_args(default_args, state_manager.init_item)

			processors = ['face_swapper']
			if self.use_enhancer:
				processors.append('face_enhancer')

			state_manager.init_item('source_paths', [self.source_path])
			state_manager.init_item('processors', processors)
			state_manager.init_item('face_selector_mode', 'one')
			state_manager.init_item('face_swapper_pixel_boost', self.pixel_boost)
			state_manager.init_item('face_mask_types', ['box', 'occlusion', 'region'] if self.clean_mask else ['box'])
			state_manager.init_item('face_mask_blur', 0.5 if self.clean_mask else 0.3)
			state_manager.init_item('execution_providers', [self.provider])
			state_manager.init_item('execution_device_ids', ['0'])
			state_manager.init_item('log_level', 'error')
			state_manager.sync_state()

			source_frames = read_static_images([self.source_path])
			if not source_frames:
				self.error_occurred.emit('Không đọc được ảnh khuôn mặt mẫu.')
				return

			out_frame = process_stream_frame(source_frames, frame)
			pix = cv_frame_to_pixmap(out_frame, 760, 520)
			self.preview_ready.emit(pix)
		except Exception as exc:
			self.error_occurred.emit(f'Lỗi xem trước: {exc}')


class WebcamWorker(QThread):
	frame_ready = Signal(QPixmap, float, str, bool)
	progress_changed = Signal(int, str)
	status_changed = Signal(str)
	error_occurred = Signal(str)

	def __init__(
		self,
		source_path: str,
		camera_id: int,
		resolution: str,
		fps: int,
		use_enhancer: bool,
		use_virtual_cam: bool,
		mirror: bool,
		show_pip: bool,
		bypass_swap: bool,
		provider: str,
	) -> None:
		super().__init__()
		self.source_path = source_path
		self.camera_id = camera_id
		self.resolution = resolution
		self.fps = fps
		self.use_enhancer = use_enhancer
		self.use_virtual_cam = use_virtual_cam
		self.mirror = mirror
		self.show_pip = show_pip
		self.bypass_swap = bypass_swap
		self.provider = provider
		self._running = True
		self._lock = threading.Lock()
		self._pending_source_path: Optional[str] = None

	def set_source_path(self, new_path: str) -> None:
		with self._lock:
			self._pending_source_path = new_path

	def stop(self) -> None:
		self._running = False

	def run(self) -> None:
		cap = None
		vcam = None
		vcam_label = ''
		try:
			self.progress_changed.emit(15, 'Đang khởi tạo cấu hình AI...')
			self.status_changed.emit('Đang khởi tạo cấu hình AI...')
			from facefusion import state_manager
			from facefusion.args import apply_args
			from facefusion.face_creator import get_many_faces
			from facefusion.program import create_program
			from facefusion.streamer import process_stream_frame
			from facefusion.vision import fit_cover_frame, read_static_images, unpack_resolution

			program = create_program()
			default_args = vars(program.parse_args(['run']))
			apply_args(default_args, state_manager.init_item)

			processors = ['face_swapper']
			if self.use_enhancer:
				processors.append('face_enhancer')

			self.progress_changed.emit(45, 'Đang nạp mô hình khuôn mặt vào GPU...')
			state_manager.init_item('source_paths', [self.source_path])
			state_manager.init_item('processors', processors)
			state_manager.init_item('face_selector_mode', 'one')
			state_manager.init_item('face_mask_types', ['box', 'occlusion'])
			state_manager.init_item('face_mask_blur', 0.45)
			state_manager.init_item('execution_providers', [self.provider])
			state_manager.init_item('execution_device_ids', ['0'])
			state_manager.init_item('execution_thread_count', 2)
			state_manager.init_item('video_memory_strategy', 'moderate')
			state_manager.init_item('log_level', 'error')
			state_manager.sync_state()

			source_frames = read_static_images([self.source_path])
			if not source_frames:
				self.error_occurred.emit('Không đọc được ảnh khuôn mặt mẫu.')
				return

			self.progress_changed.emit(75, 'Đang kết nối Camera vật lý & Camera Ảo...')
			w, h = unpack_resolution(self.resolution)
			cap = cv2.VideoCapture(self.camera_id)
			if not cap or not cap.isOpened():
				self.error_occurred.emit(f'Không mở được Camera #{self.camera_id}. Hãy kiểm tra kết nối hoặc ứng dụng khác đang chiếm camera.')
				return

			cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
			cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
			cap.set(cv2.CAP_PROP_FPS, self.fps)

			if self.use_virtual_cam:
				try:
					import pyvirtualcam

					vcam = pyvirtualcam.Camera(width=w, height=h, fps=self.fps, fmt=pyvirtualcam.PixelFormat.RGB)
					vcam_label = f' + {vcam.device}'
				except Exception as vcam_exc:
					vcam = None
					vcam_label = ' (Không tìm thấy Camera Ảo)'
					self.status_changed.emit(f'Cảnh báo Camera Ảo: {vcam_exc}')

			self.progress_changed.emit(100, f'Đang phát trực tiếp{vcam_label}')
			self.status_changed.emit(f'Đang phát trực tiếp{vcam_label}')
			last_t = time.perf_counter()
			frame_idx = 0
			face_ok = True

			while self._running and cap.isOpened():
				with self._lock:
					if self._pending_source_path:
						new_frames = read_static_images([self._pending_source_path])
						if new_frames:
							source_frames = new_frames
							self.source_path = self._pending_source_path
							state_manager.set_item('source_paths', [self.source_path])
						self._pending_source_path = None

				ok, frame = cap.read()
				if not ok or frame is None:
					continue

				if self.mirror:
					frame = cv2.flip(frame, 1)

				raw_for_pip = fit_cover_frame(frame, (w, h)) if self.show_pip else None

				if self.bypass_swap:
					out_frame = fit_cover_frame(frame, (w, h))
				else:
					if frame_idx % 15 == 0:
						try:
							face_ok = len(get_many_faces([frame])) > 0
						except Exception:
							face_ok = True
					out_frame = process_stream_frame(source_frames, frame)
					out_frame = fit_cover_frame(out_frame, (w, h))

				frame_idx += 1

				if vcam is not None:
					vcam.send(cv2.cvtColor(out_frame, cv2.COLOR_BGR2RGB))

				preview_frame = out_frame
				if raw_for_pip is not None and not self.bypass_swap:
					preview_frame = out_frame.copy()
					pw, ph = max(w // 4, 120), max(h // 4, 90)
					pip_small = cv2.resize(raw_for_pip, (pw, ph))
					cv2.rectangle(pip_small, (0, 0), (pw - 1, ph - 1), (59, 130, 246), 2)
					preview_frame[h - ph - 10 : h - 10, w - pw - 10 : w - 10] = pip_small

				now = time.perf_counter()
				dt = max(now - last_t, 1e-4)
				last_t = now
				live_fps = 1.0 / dt

				pix = cv_frame_to_pixmap(preview_frame, 760, 460)
				self.frame_ready.emit(pix, live_fps, vcam_label, face_ok)
		except Exception as exc:
			self.error_occurred.emit(f'Lỗi Webcam: {exc}')
		finally:
			if vcam is not None:
				try:
					vcam.close()
				except Exception:
					pass
			if cap is not None:
				cap.release()
			self.status_changed.emit('Đã dừng')


class FaceFusionDesktopApp(QMainWindow):
	def __init__(self) -> None:
		super().__init__()
		self.setWindowTitle('DeepFake Call Video')
		icon_path = BASE_DIR / 'app_icon.ico'
		if icon_path.is_file():
			self.setWindowIcon(QIcon(str(icon_path)))
		self.setMinimumSize(780, 520)
		self._fit_window_to_screen()

		self.default_provider, self.hardware_label = detect_hardware_capabilities()
		self.source_path: str = ''
		self.target_path: str = ''
		self.output_path: str = ''
		self.webcam_source_path: str = ''
		self.webcam_preset: str = 'smooth'
		self.media_preset: str = 'balanced'
		self.quick_faces_file: Path = BASE_DIR / 'quick_faces.json'
		self.quick_faces: List[str] = self._load_quick_list(self.quick_faces_file)

		self.process: Optional[QProcess] = None
		self.audio_process: Optional[QProcess] = None
		self.subtitle_process: Optional[QProcess] = None
		self.voice_preview_process: Optional[QProcess] = None
		self._voice_preview_wav: str = ''
		self._voice_preview_timer = QTimer(self)
		self._voice_preview_timer.setSingleShot(True)
		self._voice_preview_timer.timeout.connect(self._stop_voice_preview)
		self._pending_audio_temp: str = ''
		self._pending_sub_temp: str = ''
		self._pending_script_temp: str = ''
		self._custom_ai_script: str = ''
		self._source_lang: str = 'auto'
		self._translate_to: str = 'none'
		self._cover_regions: List[Tuple[float, float, float, float]] = [(0.04, 0.78, 0.92, 0.18)]
		self._step_queue: List[str] = []
		self._current_stage_video: str = ''
		self._current_face_output: str = ''
		self._multi_face_mappings: List[dict] = []
		self._multi_face_queue: List[dict] = []
		self._multi_face_total: int = 0
		self._multi_face_prev_temp: str = ''
		self._multi_face_cur_out: str = ''
		self._multi_face_thumb_dir: str = ''
		self.transcribe_process: Optional[QProcess] = None
		self._detect_cover_proc: Optional[QProcess] = None
		self._audio_out_buf: str = ''
		self._sub_out_buf: str = ''
		self.preview_worker: Optional[PreviewFrameWorker] = None
		self.webcam_worker: Optional[WebcamWorker] = None

		self._build_ui()
		self.setStyleSheet(FLUENT_DARK_QSS)
		self._refresh_quick_faces_bar()

	def _fit_window_to_screen(self) -> None:
		screen = QApplication.primaryScreen()
		if screen is None:
			self.resize(1140, 740)
			return
		avail = screen.availableGeometry()
		target_w = min(1220, max(780, int(avail.width() * 0.94)))
		target_h = min(840, max(540, int(avail.height() * 0.92)))
		self.resize(target_w, target_h)
		x = avail.x() + max(0, (avail.width() - target_w) // 2)
		y = avail.y() + max(0, (avail.height() - target_h) // 2)
		self.move(x, y)

	@staticmethod
	def _wrap_in_scroll(widget: QWidget) -> QScrollArea:
		widget.setObjectName('RootWidget')
		scroll = QScrollArea()
		scroll.setWidgetResizable(True)
		scroll.setFrameShape(QFrame.Shape.NoFrame)
		scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
		scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
		scroll.setStyleSheet('QScrollArea, QScrollArea > QWidget, QScrollArea > QWidget > QWidget { background-color: #0A0D14; border: none; }')
		scroll.setWidget(widget)
		return scroll

	def _build_ui(self) -> None:
		root = QWidget(objectName='RootWidget')
		self.setCentralWidget(root)
		main_layout = QHBoxLayout(root)
		main_layout.setContentsMargins(0, 0, 0, 0)
		main_layout.setSpacing(0)

		# Sidebar
		sidebar = QFrame(objectName='Sidebar')
		sidebar.setFixedWidth(212)
		sb_layout = QVBoxLayout(sidebar)
		sb_layout.setContentsMargins(14, 18, 14, 14)
		sb_layout.setSpacing(8)

		brand_row = QHBoxLayout()
		brand_row.setSpacing(8)
		icon_lbl = QLabel()
		png_icon = BASE_DIR / 'app_icon.png'
		if png_icon.is_file():
			icon_lbl.setPixmap(
				QPixmap(str(png_icon)).scaled(
					34,
					34,
					Qt.AspectRatioMode.KeepAspectRatio,
					Qt.TransformationMode.SmoothTransformation,
				)
			)
		brand_text = QVBoxLayout()
		brand_text.setSpacing(2)
		title = QLabel('DeepFake Call Video', objectName='AppTitle')
		title.setWordWrap(True)
		subtitle = QLabel('XEON EDITION • OFFLINE', objectName='AppSubtitle')
		brand_text.addWidget(title)
		brand_text.addWidget(subtitle)
		brand_row.addWidget(icon_lbl)
		brand_row.addLayout(brand_text, 1)
		sb_layout.addLayout(brand_row)
		sb_layout.addSpacing(14)

		self.nav_media_btn = self._create_nav_button('  Ảnh && Video', checked=True)
		self.nav_webcam_btn = self._create_nav_button('  Webcam Trực Tiếp')

		sb_layout.addWidget(self.nav_media_btn)
		sb_layout.addWidget(self.nav_webcam_btn)
		sb_layout.addStretch()

		hw_badge = QLabel(f'Phần cứng: {self.hardware_label}')
		hw_badge.setWordWrap(True)
		hw_badge.setStyleSheet(
			'background-color: #0B0F18; border: 1px solid #00D4FF; border-radius: 8px; padding: 9px; color: #00D4FF; font-size: 11px; font-weight: 600;'
		)
		sb_layout.addWidget(hw_badge)

		main_layout.addWidget(sidebar)

		# Content stack (wrapped in QScrollArea for full responsiveness on small laptop screens)
		self.stack = QStackedWidget()
		self.page_media = self._build_media_page()
		self.page_webcam = self._build_webcam_page()

		self.stack.addWidget(self._wrap_in_scroll(self.page_media))
		self.stack.addWidget(self._wrap_in_scroll(self.page_webcam))
		main_layout.addWidget(self.stack, 1)

		self.nav_media_btn.clicked.connect(lambda: self._switch_tab(0))
		self.nav_webcam_btn.clicked.connect(lambda: self._switch_tab(1))

	def _create_nav_button(self, text: str, checked: bool = False) -> QPushButton:
		btn = QPushButton(text)
		btn.setCheckable(True)
		btn.setChecked(checked)
		btn.setProperty('class', 'NavBtn')
		btn.setCursor(Qt.CursorShape.PointingHandCursor)
		return btn

	def _switch_tab(self, index: int) -> None:
		self.stack.setCurrentIndex(index)
		for idx, btn in enumerate([self.nav_media_btn, self.nav_webcam_btn]):
			btn.setChecked(idx == index)

	# -------------------- TAB 1: ANH & VIDEO --------------------
	def _build_media_page(self) -> QWidget:
		page = QWidget()
		layout = QVBoxLayout(page)
		layout.setContentsMargins(24, 22, 24, 20)
		layout.setSpacing(14)

		header = QLabel('Hoán đổi khuôn mặt — Ảnh & Video')
		header.setFont(QFont('Segoe UI', 16, QFont.Weight.Bold))
		layout.addWidget(header)

		# Top 2 cards: Source & Target
		files_row = QHBoxLayout()
		files_row.setSpacing(14)

		# Source card
		src_card = QFrame()
		src_card.setProperty('class', 'Card')
		src_lay = QVBoxLayout(src_card)
		src_lay.setContentsMargins(14, 14, 14, 14)
		src_lay.setSpacing(10)

		src_title = QLabel('1. Khuôn mặt mẫu (Nguồn)')
		src_title.setProperty('class', 'SectionTitle')
		self.src_preview = DropMediaLabel(
			'Kéo thả ảnh vào đây hoặc bấm nút bên dưới',
			{'.jpg', '.jpeg', '.png', '.webp', '.bmp'},
		)
		self.src_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
		self.src_preview.setMinimumHeight(125)
		self.src_preview.setMaximumHeight(155)
		self.src_preview.file_dropped.connect(self._set_source_image)
		self.src_path_label = QLabel('Hỗ trợ: JPG, PNG, WEBP')
		self.src_path_label.setProperty('class', 'Muted')
		self.src_path_label.setFixedHeight(20)
		btn_pick_src = QPushButton('Chọn ảnh khuôn mặt')
		btn_pick_src.setProperty('class', 'SecondaryBtn')
		btn_pick_src.setFixedHeight(34)
		btn_pick_src.clicked.connect(self._pick_source_image)

		self.btn_multi_face = QPushButton('Ghép nhiều mặt')
		self.btn_multi_face.setProperty('class', 'SecondaryBtn')
		self.btn_multi_face.setFixedHeight(34)
		self.btn_multi_face.setToolTip('Quét nhiều nhân vật trên ảnh/video đích và gán ảnh khuôn mặt riêng cho từng người')
		self.btn_multi_face.clicked.connect(self._open_multi_face_dialog)

		src_btn_row = QHBoxLayout()
		src_btn_row.setSpacing(8)
		src_btn_row.addWidget(btn_pick_src, 1)
		src_btn_row.addWidget(self.btn_multi_face)

		src_lay.addWidget(src_title)
		src_lay.addWidget(self.src_preview, 1)
		src_lay.addWidget(self.src_path_label)
		src_lay.addLayout(src_btn_row)

		# Target card
		tgt_card = QFrame()
		tgt_card.setProperty('class', 'Card')
		tgt_lay = QVBoxLayout(tgt_card)
		tgt_lay.setContentsMargins(14, 14, 14, 14)
		tgt_lay.setSpacing(10)

		tgt_title = QLabel('2. Ảnh hoặc Video cần ghép (Đích)')
		tgt_title.setProperty('class', 'SectionTitle')
		self.tgt_preview = DropMediaLabel(
			'Kéo thả ảnh / video vào đây hoặc bấm nút bên dưới',
			{'.mp4', '.mkv', '.avi', '.mov', '.webm', '.jpg', '.jpeg', '.png', '.webp', '.bmp'},
		)
		self.tgt_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
		self.tgt_preview.setMinimumHeight(125)
		self.tgt_preview.setMaximumHeight(155)
		self.tgt_preview.file_dropped.connect(self._set_target_media)
		self.tgt_path_label = QLabel('Hỗ trợ: MP4, MKV, AVI, MOV, JPG, PNG')
		self.tgt_path_label.setProperty('class', 'Muted')
		self.tgt_path_label.setFixedHeight(20)
		btn_pick_tgt = QPushButton('Chọn ảnh / video đích')
		btn_pick_tgt.setProperty('class', 'SecondaryBtn')
		btn_pick_tgt.setFixedHeight(34)
		btn_pick_tgt.clicked.connect(self._pick_target_media)

		tgt_lay.addWidget(tgt_title)
		tgt_lay.addWidget(self.tgt_preview, 1)
		tgt_lay.addWidget(self.tgt_path_label)
		tgt_lay.addWidget(btn_pick_tgt)

		files_row.addWidget(src_card, 1)
		files_row.addWidget(tgt_card, 1)
		layout.addLayout(files_row)

		# Options card
		opt_card = QFrame()
		opt_card.setProperty('class', 'Card')
		opt_lay = QVBoxLayout(opt_card)
		opt_lay.setContentsMargins(16, 12, 16, 12)
		opt_lay.setSpacing(10)

		row0 = QHBoxLayout()
		row0.setSpacing(8)
		lbl_mpreset = QLabel('Preset xuất file:')
		lbl_mpreset.setProperty('class', 'Muted')
		self.btn_mp_fast = QPushButton('⚡ Thử nhanh')
		self.btn_mp_balanced = QPushButton('⚖️ Chuẩn đẹp (Mặc định)')
		self.btn_mp_high = QPushButton('✨ Chất lượng cao')
		for k, btn in [
			('fast', self.btn_mp_fast),
			('balanced', self.btn_mp_balanced),
			('high', self.btn_mp_high),
		]:
			btn.setCheckable(True)
			btn.setProperty('class', 'PresetBtn')
			btn.setCursor(Qt.CursorShape.PointingHandCursor)
			btn.clicked.connect(lambda _c=False, key=k: self._select_media_preset(key))
		self.btn_mp_balanced.setChecked(True)

		row0.addWidget(lbl_mpreset)
		row0.addWidget(self.btn_mp_fast)
		row0.addWidget(self.btn_mp_balanced)
		row0.addWidget(self.btn_mp_high)
		row0.addStretch()
		opt_lay.addLayout(row0)

		row1 = QHBoxLayout()
		self.chk_enhance = QCheckBox('Làm nét mặt (GFPGAN)')
		self.chk_enhance.setChecked(True)

		self.chk_clean_mask = QCheckBox('Chống lem viền/tóc')
		self.chk_clean_mask.setChecked(True)

		lbl_dist = QLabel('Độ khớp:')
		self.slider_dist = QSlider(Qt.Orientation.Horizontal)
		self.slider_dist.setRange(20, 100)
		self.slider_dist.setValue(60)
		self.slider_dist.setFixedWidth(120)
		self.lbl_dist_val = QLabel('0.60')
		self.slider_dist.valueChanged.connect(lambda v: self.lbl_dist_val.setText(f'{v / 100:.2f}'))

		lbl_hw = QLabel('Phần cứng:')
		self.combo_provider = QComboBox()
		self.combo_provider.addItem(f'Tự động ({self.default_provider.upper()})', self.default_provider)
		self.combo_provider.addItem('GPU NVIDIA (CUDA)', 'cuda')
		self.combo_provider.addItem('CPU (Chậm hơn, chạy mọi máy)', 'cpu')

		row1.addWidget(self.chk_enhance)
		row1.addSpacing(10)
		row1.addWidget(self.chk_clean_mask)
		row1.addSpacing(12)
		row1.addWidget(lbl_dist)
		row1.addWidget(self.slider_dist)
		row1.addWidget(self.lbl_dist_val)
		row1.addStretch()
		row1.addWidget(lbl_hw)
		row1.addWidget(self.combo_provider)
		opt_lay.addLayout(row1)

		row2 = QHBoxLayout()
		row2.addWidget(QLabel('File xuất ra:'))
		self.txt_output = QLineEdit()
		self.txt_output.setPlaceholderText('Tự động tạo cạnh file gốc hoặc chọn nơi lưu...')
		btn_browse_out = QPushButton('Đổi nơi lưu')
		btn_browse_out.setProperty('class', 'SecondaryBtn')
		btn_browse_out.clicked.connect(self._pick_output_path)
		self.chk_reuse_face = QCheckBox('Dùng lại bản ghép mặt đã có')
		self.chk_reuse_face.setChecked(True)
		self.chk_reuse_face.setToolTip('Nếu đã có file *_face.mp4 từ lần chạy trước, bỏ qua bước ghép mặt GPU và chỉ chạy đổi giọng')
		row2.addWidget(self.txt_output, 1)
		row2.addWidget(btn_browse_out)
		row2.addSpacing(8)
		row2.addWidget(self.chk_reuse_face)
		opt_lay.addLayout(row2)

		row3 = QHBoxLayout()
		row3.addWidget(QLabel('Giọng nói (Video):'))
		self.combo_voice_mode = QComboBox()
		self.combo_voice_mode.addItem('Giữ nguyên giọng gốc', 'original')
		self.combo_voice_mode.addItem('Tắt tiếng gốc (Mute)', 'mute')
		self.combo_voice_mode.addItem('Nữ - Hoài My', 'ai_vi_hoaimy')
		self.combo_voice_mode.addItem('Nam - Nam Minh', 'ai_vi_namminh')
		self.combo_voice_mode.addItem('VieNeu - Giọng mẫu', 'vieneu_preset')
		self.combo_voice_mode.addItem('VieNeu - Nhái giọng', 'vieneu_clone')
		self.combo_voice_mode.addItem('Thay bằng file âm thanh khác', 'replace_audio')
		self.combo_voice_mode.currentIndexChanged.connect(self._on_voice_mode_changed)

		lbl_speed = QLabel('Tốc độ:')
		self.spin_speed = SignedPercentSpinBox()
		self.spin_speed.setFixedWidth(96)
		self.spin_speed.setEnabled(False)
		self.spin_speed.setToolTip(
			'Nhập số % nhanh/chậm tùy ý (từ -50% đến +100%).\n'
			'Ví dụ: +10% đọc nhanh hơn 10%, -5% đọc chậm hơn 5%, +50% nhanh hơn 50%, 0% mặc định.'
		)

		self.btn_preview_voice = QPushButton('Nghe thử')
		self.btn_preview_voice.setProperty('class', 'SecondaryBtn')
		self.btn_preview_voice.setFixedWidth(96)
		self.btn_preview_voice.clicked.connect(self._toggle_voice_preview)

		row3.addWidget(self.combo_voice_mode, 1)
		row3.addSpacing(10)
		row3.addWidget(lbl_speed)
		row3.addWidget(self.spin_speed)
		row3.addSpacing(6)
		row3.addWidget(self.btn_preview_voice)
		opt_lay.addLayout(row3)

		self.voice_replace_row = QWidget()
		row4 = QHBoxLayout(self.voice_replace_row)
		row4.setContentsMargins(0, 0, 0, 0)
		row4.addWidget(QLabel('Âm thanh thay thế:'))
		self.txt_audio_replace = QLineEdit()
		self.txt_audio_replace.setPlaceholderText('Chọn file .mp3, .wav, .m4a... để thay thế hoàn toàn giọng gốc')
		btn_browse_audio = QPushButton('Chọn file âm thanh')
		btn_browse_audio.setProperty('class', 'SecondaryBtn')
		btn_browse_audio.clicked.connect(self._pick_replace_audio)
		row4.addWidget(self.txt_audio_replace, 1)
		row4.addWidget(btn_browse_audio)
		self.voice_replace_row.setVisible(False)
		opt_lay.addWidget(self.voice_replace_row)

		self.vieneu_preset_row = QWidget()
		row_vp = QHBoxLayout(self.vieneu_preset_row)
		row_vp.setContentsMargins(0, 0, 0, 0)
		row_vp.addWidget(QLabel('Kho giọng VieNeu:'))
		self.combo_vieneu_voice = QComboBox()
		for label, vid in (
			('Nữ Bắc - Trúc Ly', 'Trúc Ly'),
			('Nữ Bắc - Mai Anh', 'Mai Anh'),
			('Nữ Bắc - Ngọc Huyền', 'Ngọc Huyền'),
			('Nữ Bắc - Ngọc Linh', 'Ngọc Linh'),
			('Nữ Bắc - Đoan Trang', 'Đoan Trang'),
			('Nữ Bắc - Quỳnh Anh', 'Quỳnh Anh'),
			('Nữ Trung - Ngọc Trân', 'Ngọc Trân'),
			('Nữ Nam - Thùy Dung', 'Thùy Dung'),
			('Nữ Nam - Thục Đoan', 'Thục Đoan'),
			('Nữ Nam - Mỹ Duyên', 'Mỹ Duyên'),
			('Nữ Nam - Kim Thanh', 'Kim Thanh'),
			('Nam Bắc - Hải Đăng', 'Hải Đăng'),
			('Nam Bắc - Thiện Minh', 'Thiện Minh'),
			('Nam Bắc - Thiền Tâm Đức', 'Thiền Tâm Đức'),
			('Nam Bắc - Minh Đức', 'Minh Đức'),
			('Nam Bắc - Phạm Tuyên', 'Phạm Tuyên'),
			('Nam Bắc - Xuân Vĩnh', 'Xuân Vĩnh'),
			('Nam Bắc - Thanh Bình', 'Thanh Bình'),
			('Nam Bắc - Quốc Tuấn', 'Quốc Tuấn'),
			('Nam Bắc - Adam bựa', 'Adam bựa'),
			('Nam Trung - Quang Sơn', 'Quang Sơn'),
			('Nam Nam - Thái Sơn', 'Thái Sơn'),
			('Nam Nam - Minh Triết', 'Minh Triết'),
			('Nam Nam - Đức Trí', 'Đức Trí'),
			('Nam Nam - Adam', 'Adam'),
		):
			self.combo_vieneu_voice.addItem(label, vid)
		row_vp.addWidget(self.combo_vieneu_voice, 1)
		self.vieneu_preset_row.setVisible(False)
		opt_lay.addWidget(self.vieneu_preset_row)

		self.vieneu_clone_row = QWidget()
		row_vc = QHBoxLayout(self.vieneu_clone_row)
		row_vc.setContentsMargins(0, 0, 0, 0)
		row_vc.addWidget(QLabel('Giọng mẫu (3-5s):'))
		self.txt_clone_ref = QLineEdit()
		self.txt_clone_ref.setPlaceholderText('Chọn file âm thanh / video mẫu 3-5 giây rõ tiếng để nhái giọng...')
		btn_browse_clone = QPushButton('Chọn giọng mẫu')
		btn_browse_clone.setProperty('class', 'SecondaryBtn')
		btn_browse_clone.clicked.connect(self._pick_clone_ref_audio)
		row_vc.addWidget(self.txt_clone_ref, 1)
		row_vc.addWidget(btn_browse_clone)
		self.vieneu_clone_row.setVisible(False)
		opt_lay.addWidget(self.vieneu_clone_row)

		self.ai_voice_row = QWidget()
		row_ai = QHBoxLayout(self.ai_voice_row)
		row_ai.setContentsMargins(0, 0, 0, 0)
		row_ai.addWidget(QLabel('Lời thoại AI:'))
		self.lbl_ai_script_status = QLabel('Tự động nhận diện lời nói & căn khớp thời gian theo video gốc')
		self.lbl_ai_script_status.setProperty('class', 'Muted')
		self.btn_edit_ai_script = QPushButton('Chép / Sửa lời gốc')
		self.btn_edit_ai_script.setProperty('class', 'SecondaryBtn')
		self.btn_edit_ai_script.clicked.connect(self._open_ai_script_editor)
		self.btn_reset_ai_script = QPushButton('Tự động')
		self.btn_reset_ai_script.setProperty('class', 'SecondaryBtn')
		self.btn_reset_ai_script.setVisible(False)
		self.btn_reset_ai_script.clicked.connect(self._reset_ai_script)
		row_ai.addWidget(self.lbl_ai_script_status, 1)
		row_ai.addWidget(self.btn_edit_ai_script)
		row_ai.addWidget(self.btn_reset_ai_script)
		self.ai_voice_row.setVisible(False)
		opt_lay.addWidget(self.ai_voice_row)

		row_sub = QHBoxLayout()
		self.chk_add_subtitle = QCheckBox('Phụ đề khớp tiếng')
		self.chk_add_subtitle.setChecked(False)
		self.chk_add_subtitle.toggled.connect(self._sync_sub_step_checkbox)
		self.combo_sub_style = QComboBox()
		self.combo_sub_style.addItem('Trắng viền đen', 'white_outline')
		self.combo_sub_style.addItem('Vàng viền đen', 'yellow_outline')
		self.combo_sub_style.addItem('Nền tối mờ', 'dark_box')
		self.combo_sub_pos = QComboBox()
		self.combo_sub_pos.addItem('Dưới', 'bottom')
		self.combo_sub_pos.addItem('Giữa', 'middle')
		self.combo_sub_pos.addItem('Trên', 'top')
		self.combo_cover_mode = QComboBox()
		self.combo_cover_mode.addItem('Không che', 'none')
		self.combo_cover_mode.addItem('Làm mờ (Blur)', 'blur')
		self.combo_cover_mode.addItem('Xóa chữ (Delogo)', 'delogo')
		self.combo_cover_mode.addItem('Thanh nền tối', 'dark_bar')
		self.combo_cover_mode.currentIndexChanged.connect(self._sync_sub_step_checkbox)
		self.btn_pick_cover_region = QPushButton('Chọn vùng che')
		self.btn_pick_cover_region.setProperty('class', 'SecondaryBtn')
		self.btn_pick_cover_region.clicked.connect(self._open_cover_region_picker)

		self.btn_auto_detect_cover = QPushButton('Quét tất cả chữ/logo')
		self.btn_auto_detect_cover.setProperty('class', 'SecondaryBtn')
		self.btn_auto_detect_cover.clicked.connect(self._auto_detect_cover_regions)

		row_sub.addWidget(self.chk_add_subtitle)
		row_sub.addWidget(self.combo_sub_style)
		row_sub.addWidget(self.combo_sub_pos)
		row_sub.addSpacing(8)
		row_sub.addWidget(QLabel('Che chữ/logo:'))
		row_sub.addWidget(self.combo_cover_mode)
		row_sub.addWidget(self.btn_pick_cover_region)
		row_sub.addWidget(self.btn_auto_detect_cover)
		opt_lay.addLayout(row_sub)

		layout.addWidget(opt_card)

		# Action & Progress
		act_row = QHBoxLayout()
		self.btn_start_media = QPushButton('Bắt đầu xử lý')
		self.btn_start_media.setProperty('class', 'PrimaryBtn')
		self.btn_start_media.clicked.connect(self._start_media_job)

		self.chk_step_face = QCheckBox('1. Ghép mặt')
		self.chk_step_face.setChecked(True)
		self.chk_step_voice = QCheckBox('2. Đổi giọng')
		self.chk_step_voice.setChecked(False)
		self.chk_step_sub = QCheckBox('3. Phụ đề / Che chữ')
		self.chk_step_sub.setChecked(False)

		self.btn_stop_media = QPushButton('Dừng')
		self.btn_stop_media.setProperty('class', 'DangerBtn')
		self.btn_stop_media.setEnabled(False)
		self.btn_stop_media.clicked.connect(self._stop_media_job)

		self.btn_preview_frame = QPushButton('Xem trước 1 khung')
		self.btn_preview_frame.setProperty('class', 'SecondaryBtn')
		self.btn_preview_frame.clicked.connect(self._preview_single_frame)

		self.btn_open_result = QPushButton('Mở kết quả')
		self.btn_open_result.setProperty('class', 'SecondaryBtn')
		self.btn_open_result.setEnabled(False)
		self.btn_open_result.clicked.connect(self._open_output_file)

		self.btn_open_folder = QPushButton('Mở thư mục')
		self.btn_open_folder.setProperty('class', 'SecondaryBtn')
		self.btn_open_folder.setEnabled(False)
		self.btn_open_folder.clicked.connect(self._open_output_folder)

		act_row.addWidget(self.btn_start_media)
		act_row.addSpacing(6)
		act_row.addWidget(self.chk_step_face)
		act_row.addWidget(self.chk_step_voice)
		act_row.addWidget(self.chk_step_sub)
		act_row.addSpacing(6)
		act_row.addWidget(self.btn_stop_media)
		act_row.addWidget(self.btn_preview_frame)
		act_row.addStretch()
		act_row.addWidget(self.btn_open_result)
		act_row.addWidget(self.btn_open_folder)
		layout.addLayout(act_row)

		progress_card = QFrame()
		progress_card.setProperty('class', 'Card')
		prog_lay = QVBoxLayout(progress_card)
		prog_lay.setContentsMargins(16, 12, 16, 12)
		prog_lay.setSpacing(8)

		prog_top = QHBoxLayout()
		self.lbl_progress_stage = QLabel('Sẵn sàng xử lý')
		self.lbl_progress_stage.setStyleSheet('font-weight: 600; color: #E5E7EB;')
		self.lbl_progress_pct = QLabel('0%')
		self.lbl_progress_pct.setStyleSheet('font-size: 16px; font-weight: 700; color: #A3E635;')
		prog_top.addWidget(self.lbl_progress_stage)
		prog_top.addStretch()
		prog_top.addWidget(self.lbl_progress_pct)

		self.progress_bar = QProgressBar()
		self.progress_bar.setRange(0, 100)
		self.progress_bar.setValue(0)
		self.progress_bar.setTextVisible(False)

		prog_lay.addLayout(prog_top)
		prog_lay.addWidget(self.progress_bar)
		layout.addWidget(progress_card)

		self.log_box = QPlainTextEdit()
		self.log_box.setReadOnly(True)
		self.log_box.setFixedHeight(92)
		self.log_box.setPlaceholderText('Nhật ký xử lý sẽ hiển thị tại đây...')
		layout.addWidget(self.log_box)

		return page

	# -------------------- TAB 2: WEBCAM TRUC TIEP --------------------
	def _build_webcam_page(self) -> QWidget:
		page = QWidget()
		layout = QVBoxLayout(page)
		layout.setContentsMargins(24, 22, 24, 20)
		layout.setSpacing(14)

		header_row = QHBoxLayout()
		header = QLabel('Webcam Trực Tiếp (Deepfake Camera)')
		header.setFont(QFont('Segoe UI', 16, QFont.Weight.Bold))
		self.lbl_face_lock = QLabel('● Chờ bật Camera')
		self.lbl_face_lock.setStyleSheet('color: #9CA3AF; font-weight: 600; font-size: 12px;')
		self.lbl_webcam_fps = QLabel('FPS: -- | Trạng thái: Chưa bật')
		self.lbl_webcam_fps.setStyleSheet('color: #00D4FF; font-weight: 600;')
		header_row.addWidget(header)
		header_row.addSpacing(14)
		header_row.addWidget(self.lbl_face_lock)
		header_row.addStretch()
		header_row.addWidget(self.lbl_webcam_fps)
		layout.addLayout(header_row)

		ctrl_card = QFrame()
		ctrl_card.setProperty('class', 'Card')
		ctrl_vbox = QVBoxLayout(ctrl_card)
		ctrl_vbox.setContentsMargins(14, 12, 14, 12)
		ctrl_vbox.setSpacing(10)

		ctrl_lay = QHBoxLayout()
		ctrl_lay.setSpacing(10)

		btn_wc_src = QPushButton('Chọn ảnh mặt mẫu')
		btn_wc_src.setProperty('class', 'SecondaryBtn')
		btn_wc_src.clicked.connect(self._pick_webcam_source)
		self.lbl_wc_src = QLabel('Chưa chọn ảnh')
		self.lbl_wc_src.setProperty('class', 'Muted')

		self.combo_cam = QComboBox()
		self.combo_cam.setMinimumWidth(115)
		self.combo_cam.addItem('Camera 0 (Mặc định)', 0)
		QTimer.singleShot(300, self._scan_cameras)

		self.chk_wc_vcam = QCheckBox('Camera Ảo (Zalo/Mess)')
		self.chk_wc_vcam.setChecked(True)

		ctrl_lay.addWidget(btn_wc_src)
		ctrl_lay.addWidget(self.lbl_wc_src, 1)
		ctrl_lay.addWidget(QLabel('Camera:'))
		ctrl_lay.addWidget(self.combo_cam)
		ctrl_lay.addWidget(self.chk_wc_vcam)

		preset_row = QHBoxLayout()
		preset_row.setSpacing(8)
		preset_lbl = QLabel('Preset Call Video:')
		preset_lbl.setProperty('class', 'Muted')
		self.btn_preset_smooth = QPushButton('⚡ Siêu mượt (Zalo / Mess)')
		self.btn_preset_balanced = QPushButton('⚖️ Cân bằng HD')
		self.btn_preset_sharp = QPushButton('✨ Siêu nét')

		for key, btn in [
			('smooth', self.btn_preset_smooth),
			('balanced', self.btn_preset_balanced),
			('sharp', self.btn_preset_sharp),
		]:
			btn.setCheckable(True)
			btn.setProperty('class', 'PresetBtn')
			btn.setCursor(Qt.CursorShape.PointingHandCursor)
			btn.clicked.connect(lambda _checked=False, k=key: self._select_webcam_preset(k))

		self.btn_preset_smooth.setChecked(True)

		preset_row.addWidget(preset_lbl)
		preset_row.addWidget(self.btn_preset_smooth)
		preset_row.addWidget(self.btn_preset_balanced)
		preset_row.addWidget(self.btn_preset_sharp)
		preset_row.addSpacing(10)

		self.chk_wc_mirror = QCheckBox('Lật gương')
		self.chk_wc_mirror.setChecked(True)
		self.chk_wc_mirror.toggled.connect(self._toggle_mirror_wc)

		self.chk_wc_pip = QCheckBox('PiP gốc')
		self.chk_wc_pip.setChecked(False)
		self.chk_wc_pip.toggled.connect(self._toggle_pip_wc)

		preset_row.addWidget(self.chk_wc_mirror)
		preset_row.addWidget(self.chk_wc_pip)
		preset_row.addStretch()

		self.quick_faces_row = QHBoxLayout()
		self.quick_faces_row.setSpacing(6)
		self.quick_faces_row.addWidget(QLabel('Đổi mặt nhanh:'))

		ctrl_vbox.addLayout(ctrl_lay)
		ctrl_vbox.addLayout(preset_row)
		ctrl_vbox.addLayout(self.quick_faces_row)
		layout.addWidget(ctrl_card)

		wc_prog_row = QHBoxLayout()
		self.lbl_wc_stage = QLabel('Sẵn sàng')
		self.lbl_wc_stage.setProperty('class', 'Muted')
		self.lbl_wc_pct = QLabel('0%')
		self.lbl_wc_pct.setStyleSheet('font-weight: 700; color: #A3E635; font-size: 12px;')
		self.wc_progress_bar = QProgressBar()
		self.wc_progress_bar.setRange(0, 100)
		self.wc_progress_bar.setValue(0)
		self.wc_progress_bar.setTextVisible(False)
		self.wc_progress_bar.setFixedWidth(220)
		wc_prog_row.addWidget(self.lbl_wc_stage)
		wc_prog_row.addStretch()
		wc_prog_row.addWidget(self.wc_progress_bar)
		wc_prog_row.addWidget(self.lbl_wc_pct)
		layout.addLayout(wc_prog_row)

		self.webcam_view = QLabel('Chọn ảnh khuôn mặt mẫu rồi bấm "Bắt đầu Camera"', objectName='PreviewBox')
		self.webcam_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
		layout.addWidget(self.webcam_view, 1)

		wc_act = QHBoxLayout()
		self.btn_start_wc = QPushButton('Bắt đầu Camera')
		self.btn_start_wc.setProperty('class', 'PrimaryBtn')
		self.btn_start_wc.clicked.connect(self._start_webcam)

		self.btn_stop_wc = QPushButton('Dừng Camera')
		self.btn_stop_wc.setProperty('class', 'DangerBtn')
		self.btn_stop_wc.setEnabled(False)
		self.btn_stop_wc.clicked.connect(self._stop_webcam)

		self.btn_bypass_wc = QPushButton('Tạm tắt ghép (Camera gốc)')
		self.btn_bypass_wc.setCheckable(True)
		self.btn_bypass_wc.setProperty('class', 'PresetBtn')
		self.btn_bypass_wc.clicked.connect(self._toggle_bypass_wc)

		wc_act.addStretch()
		wc_act.addWidget(self.btn_start_wc)
		wc_act.addWidget(self.btn_stop_wc)
		wc_act.addWidget(self.btn_bypass_wc)
		wc_act.addStretch()
		layout.addLayout(wc_act)

		return page

	# -------------------- TAB 3: HE THONG & OFFLINE --------------------
	def _build_system_page(self) -> QWidget:
		page = QWidget()
		layout = QVBoxLayout(page)
		layout.setContentsMargins(24, 22, 24, 20)
		layout.setSpacing(14)

		header = QLabel('Trạng thái Hệ thống & Gói Offline')
		header.setFont(QFont('Segoe UI', 16, QFont.Weight.Bold))
		layout.addWidget(header)

		card = QFrame()
		card.setProperty('class', 'Card')
		card_lay = QVBoxLayout(card)
		card_lay.setContentsMargins(16, 16, 16, 16)
		card_lay.setSpacing(8)

		self.sys_summary = QPlainTextEdit()
		self.sys_summary.setReadOnly(True)
		card_lay.addWidget(self.sys_summary)

		btn_refresh = QPushButton('Kiểm tra lại trạng thái Offline')
		btn_refresh.setProperty('class', 'SecondaryBtn')
		btn_refresh.clicked.connect(self._refresh_system_info)
		card_lay.addWidget(btn_refresh, alignment=Qt.AlignmentFlag.AlignLeft)

		layout.addWidget(card, 1)
		return page

	# -------------------- HANDLERS --------------------
	def _load_quick_list(self, file_path: Path) -> List[str]:
		try:
			if file_path.is_file():
				data = json.loads(file_path.read_text(encoding='utf-8'))
				return [p for p in data if isinstance(p, str) and os.path.isfile(p)][:5]
		except Exception:
			pass
		return []

	def _save_quick_list(self, file_path: Path, items: List[str]) -> None:
		try:
			file_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding='utf-8')
		except Exception:
			pass

	def _save_quick_faces(self) -> None:
		self._save_quick_list(self.quick_faces_file, self.quick_faces)

	def _add_quick_face(self, path: str) -> None:
		if not path or not os.path.isfile(path):
			return
		norm = str(Path(path).resolve())
		faces = [norm] + [p for p in self.quick_faces if str(Path(p).resolve()) != norm]
		self.quick_faces = faces[:5]
		self._save_quick_faces()
		self._refresh_quick_faces_bar()

	def _remove_quick_face(self, path: str) -> None:
		norm = str(Path(path).resolve())
		self.quick_faces = [p for p in self.quick_faces if str(Path(p).resolve()) != norm]
		self._save_quick_faces()
		self._refresh_quick_faces_bar()

	def _clear_quick_faces(self) -> None:
		self.quick_faces = []
		self._save_quick_faces()
		self._refresh_quick_faces_bar()

	def _refresh_quick_faces_bar(self) -> None:
		while self.quick_faces_row.count() > 1:
			item = self.quick_faces_row.takeAt(1)
			if item.widget():
				item.widget().deleteLater()

		if not self.quick_faces:
			empty = QLabel('Chưa có ảnh lưu nhanh (tự lưu khi bạn chọn ảnh mẫu)')
			empty.setProperty('class', 'Muted')
			self.quick_faces_row.addWidget(empty)
			self.quick_faces_row.addStretch()
			return

		for face_path in self.quick_faces:
			chip = QFrame()
			chip_lay = QHBoxLayout(chip)
			chip_lay.setContentsMargins(0, 0, 0, 0)
			chip_lay.setSpacing(2)

			btn = QPushButton(Path(face_path).name)
			btn.setCheckable(True)
			btn.setChecked(bool(self.webcam_source_path and Path(face_path) == Path(self.webcam_source_path)))
			btn.setProperty('class', 'PresetBtn')
			btn.setCursor(Qt.CursorShape.PointingHandCursor)
			btn.clicked.connect(lambda _c=False, p=face_path: self._hot_swap_webcam_face(p))

			btn_del = QPushButton('✕')
			btn_del.setToolTip('Xóa ảnh này khỏi danh sách nhanh')
			btn_del.setFixedSize(24, 28)
			btn_del.setCursor(Qt.CursorShape.PointingHandCursor)
			btn_del.setStyleSheet(
				'QPushButton { background-color: #1A2333; color: #94A3B8; border: 1px solid #26354D; border-radius: 6px; font-weight: 700; }'
				'QPushButton:hover { background-color: #7F1D1D; color: #FFFFFF; border-color: #EF4444; }'
			)
			btn_del.clicked.connect(lambda _c=False, p=face_path: self._remove_quick_face(p))

			chip_lay.addWidget(btn)
			chip_lay.addWidget(btn_del)
			self.quick_faces_row.addWidget(chip)

		self.quick_faces_row.addStretch()
		btn_clear = QPushButton('Xóa hết')
		btn_clear.setProperty('class', 'SecondaryBtn')
		btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
		btn_clear.clicked.connect(self._clear_quick_faces)
		self.quick_faces_row.addWidget(btn_clear)

	def _hot_swap_webcam_face(self, path: str) -> None:
		if not os.path.isfile(path):
			return
		self.webcam_source_path = path
		self.lbl_wc_src.setText(Path(path).name)
		if self.webcam_worker and self.webcam_worker.isRunning():
			self.webcam_worker.set_source_path(path)
		self._refresh_quick_faces_bar()

	def _set_source_image(self, path: str) -> None:
		if path and os.path.isfile(path):
			self.source_path = path
			self.src_path_label.setText(Path(path).name)
			max_w = max(self.src_preview.width() - 12, 240)
			max_h = max(self.src_preview.height() - 12, 115)
			pix = load_media_thumbnail(path, max_w, max_h)
			if pix:
				self.src_preview.setPixmap(pix)
			if not self.webcam_source_path:
				self.webcam_source_path = path
				self.lbl_wc_src.setText(Path(path).name)
			self._add_quick_face(path)

	def _pick_source_image(self) -> None:
		path, _ = QFileDialog.getOpenFileName(
			self,
			'Chọn ảnh khuôn mặt mẫu',
			'',
			'Ảnh (*.jpg *.jpeg *.png *.webp *.bmp)',
		)
		if path:
			self._set_source_image(path)

	def _set_target_media(self, path: str) -> None:
		if path and os.path.isfile(path):
			self.target_path = path
			self.tgt_path_label.setText(Path(path).name)
			max_w = max(self.tgt_preview.width() - 12, 240)
			max_h = max(self.tgt_preview.height() - 12, 115)
			pix = load_media_thumbnail(path, max_w, max_h)
			if pix:
				self.tgt_preview.setPixmap(pix)
			tgt = Path(path)
			default_out = tgt.with_name(f'{tgt.stem}_ketqua{tgt.suffix}')
			self.output_path = str(default_out)
			self.txt_output.setText(self.output_path)
			self._reset_ai_script()
			self._clear_multi_face_mappings()

	def _pick_target_media(self) -> None:
		path, _ = QFileDialog.getOpenFileName(
			self,
			'Chọn ảnh hoặc video cần ghép',
			'',
			'Ảnh & Video (*.mp4 *.mkv *.avi *.mov *.webm *.jpg *.jpeg *.png *.webp)',
		)
		if path:
			self._set_target_media(path)

	def _select_media_preset(self, preset_key: str) -> None:
		self.media_preset = preset_key
		self.btn_mp_fast.setChecked(preset_key == 'fast')
		self.btn_mp_balanced.setChecked(preset_key == 'balanced')
		self.btn_mp_high.setChecked(preset_key == 'high')
		if preset_key == 'fast':
			self.chk_enhance.setChecked(False)
			self.chk_clean_mask.setChecked(False)
		elif preset_key == 'balanced':
			self.chk_enhance.setChecked(True)
			self.chk_clean_mask.setChecked(True)
		else:
			self.chk_enhance.setChecked(True)
			self.chk_clean_mask.setChecked(True)

	def _preview_single_frame(self) -> None:
		if not self.source_path or not os.path.isfile(self.source_path):
			QMessageBox.warning(self, 'Thiếu thông tin', 'Vui lòng chọn Ảnh khuôn mặt mẫu (Nguồn).')
			return
		if not self.target_path or not os.path.isfile(self.target_path):
			QMessageBox.warning(self, 'Thiếu thông tin', 'Vui lòng chọn Ảnh hoặc Video đích.')
			return

		pixel_boost = '256x256' if self.media_preset == 'fast' else '512x512'
		provider = self.combo_provider.currentData()
		self.btn_preview_frame.setEnabled(False)
		self.lbl_progress_stage.setText('Đang tạo ảnh xem trước 1 khung hình...')
		self.lbl_progress_pct.setText('...')
		self.progress_bar.setRange(0, 0)

		self.preview_worker = PreviewFrameWorker(
			source_path=self.source_path,
			target_path=self.target_path,
			use_enhancer=self.chk_enhance.isChecked(),
			clean_mask=self.chk_clean_mask.isChecked(),
			pixel_boost=pixel_boost,
			provider=provider,
		)
		self.preview_worker.preview_ready.connect(self._on_preview_ready)
		self.preview_worker.error_occurred.connect(self._on_preview_error)
		self.preview_worker.start()

	def _on_preview_ready(self, pix: QPixmap) -> None:
		self.btn_preview_frame.setEnabled(True)
		self.progress_bar.setRange(0, 100)
		self.progress_bar.setValue(100)
		self.lbl_progress_stage.setText('Đã tạo xem trước 1 khung hình')
		self.lbl_progress_pct.setText('100%')

		dlg = QDialog(self)
		dlg.setWindowTitle('Xem trước nhanh 1 khung hình — DeepFake Call Video')
		dlg.setStyleSheet('background-color: #131317; color: #F3F4F6;')
		v = QVBoxLayout(dlg)
		lbl = QLabel()
		lbl.setPixmap(pix)
		lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
		v.addWidget(lbl)
		dlg.exec()

	def _on_preview_error(self, msg: str) -> None:
		self.btn_preview_frame.setEnabled(True)
		self.progress_bar.setRange(0, 100)
		self.progress_bar.setValue(0)
		self.lbl_progress_pct.setText('0%')
		self.lbl_progress_stage.setText('Lỗi xem trước')
		QMessageBox.warning(self, 'Lỗi xem trước', msg)

	def _pick_output_path(self) -> None:
		default_name = self.txt_output.text().strip() or 'ketqua.mp4'
		path, _ = QFileDialog.getSaveFileName(self, 'Chọn nơi lưu kết quả', default_name)
		if path:
			self.output_path = path
			self.txt_output.setText(path)

	def _pick_webcam_source(self) -> None:
		path, _ = QFileDialog.getOpenFileName(
			self,
			'Chọn ảnh khuôn mặt mẫu cho Webcam',
			'',
			'Ảnh (*.jpg *.jpeg *.png *.webp *.bmp)',
		)
		if path:
			self._add_quick_face(path)
			self._hot_swap_webcam_face(path)

	def _scan_cameras(self) -> None:
		class _CameraScanThread(QThread):
			cameras_found = Signal(list)

			def run(self) -> None:
				backend = cv2.CAP_DSHOW if sys.platform.startswith('win') else cv2.CAP_ANY
				found = []
				for idx in range(4):
					cap = cv2.VideoCapture(idx, backend)
					if cap.isOpened():
						found.append(idx)
						cap.release()
				self.cameras_found.emit(found)

		self._cam_scan_thread = _CameraScanThread(self)
		self._cam_scan_thread.cameras_found.connect(self._apply_scanned_cameras)
		self._cam_scan_thread.start()

	def _apply_scanned_cameras(self, found: List[int]) -> None:
		if not found:
			return
		current_data = self.combo_cam.currentData()
		self.combo_cam.clear()
		for idx in found:
			self.combo_cam.addItem(f'Camera #{idx}', idx)
		if current_data in found:
			pos = self.combo_cam.findData(current_data)
			if pos >= 0:
				self.combo_cam.setCurrentIndex(pos)

	@staticmethod
	def _is_ai_voice_mode(mode: str) -> bool:
		return mode in ('ai_vi_hoaimy', 'ai_vi_namminh', 'vieneu_preset', 'vieneu_clone')

	def _get_stage_paths(self, out_path: str, voice_mode: str) -> Tuple[str, str, str]:
		p = Path(out_path)
		base = p.stem[:-7] if p.stem.endswith('_ketqua') else p.stem
		face_path = str(p.with_name(f'{base}_face{p.suffix}'))
		transcript_path = str(p.with_name(f'{base}_transcript.txt'))
		voice_wav_path = str(p.with_name(f'{base}_voice_{voice_mode}.wav'))
		return face_path, transcript_path, voice_wav_path

	def _set_media_buttons_running(self, running: bool) -> None:
		self.btn_start_media.setEnabled(not running)
		self.chk_step_face.setEnabled(not running)
		self.chk_step_voice.setEnabled(not running)
		self.chk_step_sub.setEnabled(not running)
		self.btn_stop_media.setEnabled(running)
		if running:
			self.btn_open_result.setEnabled(False)
			self.btn_open_folder.setEnabled(False)

	def _sync_sub_step_checkbox(self) -> None:
		if hasattr(self, 'chk_step_sub'):
			self.chk_step_sub.setChecked(self._needs_subtitle_step())
		if hasattr(self, 'ai_voice_row'):
			mode = self.combo_voice_mode.currentData()
			self.ai_voice_row.setVisible(self._is_ai_voice_mode(mode) or self.chk_add_subtitle.isChecked())

	def _needs_subtitle_step(self) -> bool:
		return self.chk_add_subtitle.isChecked() or self.combo_cover_mode.currentData() != 'none'

	@staticmethod
	def _kill_process_tree(proc: Optional[QProcess]) -> None:
		if proc is None:
			return
		try:
			if proc.state() == QProcess.ProcessState.NotRunning:
				return
			pid = int(proc.processId() or 0)
			if sys.platform.startswith('win') and pid > 0:
				subprocess.run(
					['taskkill', '/F', '/T', '/PID', str(pid)],
					stdout=subprocess.DEVNULL,
					stderr=subprocess.DEVNULL,
					timeout=4,
					creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
				)
			if proc.state() != QProcess.ProcessState.NotRunning:
				proc.kill()
				proc.waitForFinished(1500)
		except Exception:
			pass

	def _auto_detect_cover_regions(self) -> None:
		if not self.target_path or not os.path.isfile(self.target_path):
			QMessageBox.warning(self, 'Chưa có Ảnh / Video đích', 'Vui lòng chọn Ảnh hoặc Video đích ở mục 2 trước khi quét.')
			return

		self._kill_process_tree(self._detect_cover_proc)
		self.btn_auto_detect_cover.setEnabled(False)
		self.btn_auto_detect_cover.setText('Đang quét...')
		fd, json_out = tempfile.mkstemp(prefix='df_det_', suffix='.json')
		os.close(fd)

		proc = QProcess(self)
		proc.setWorkingDirectory(str(BASE_DIR))

		def _done(code: int, _st) -> None:
			self.btn_auto_detect_cover.setEnabled(True)
			self.btn_auto_detect_cover.setText('Quét tất cả chữ/logo')
			if code == 0 and os.path.isfile(json_out):
				try:
					raw_list = json.loads(Path(json_out).read_text(encoding='utf-8'))
					boxes = [tuple(float(x) for x in b) for b in raw_list if len(b) == 4]
					if boxes:
						self._cover_regions = boxes
						self.btn_pick_cover_region.setText(f'Chọn vùng che ({len(boxes)})')
						if self.combo_cover_mode.currentData() == 'none':
							idx = self.combo_cover_mode.findData('blur')
							if idx >= 0:
								self.combo_cover_mode.setCurrentIndex(idx)
						self.chk_step_sub.setChecked(True)
						self.log_box.appendPlainText(f'Đã tự động phát hiện {len(boxes)} vùng chữ/logo! (Bấm "Chọn vùng che" nếu muốn xem hoặc bỏ bớt).')
					else:
						QMessageBox.information(self, 'Kết quả quét', 'Không phát hiện chữ hoặc logo tĩnh nào nổi bật trên ảnh/video này.')
				except Exception as exc:
					QMessageBox.warning(self, 'Lỗi quét', str(exc))
			else:
				QMessageBox.warning(self, 'Lỗi quét', 'Không thể chạy quét tự động chữ/logo.')
			try:
				os.remove(json_out)
			except OSError:
				pass

		proc.finished.connect(_done)
		proc.start(
			sys.executable,
			[str(BASE_DIR / 'subtitle_processor.py'), '--action', 'detect-regions', '--input', self.target_path, '--output', json_out],
		)
		self._detect_cover_proc = proc

	def _open_cover_region_picker(self) -> None:
		if not self.target_path or not os.path.isfile(self.target_path):
			QMessageBox.warning(self, 'Chưa có Ảnh / Video đích', 'Vui lòng chọn Ảnh hoặc Video đích ở mục 2 để lấy khung hình chọn vùng che.')
			return

		if self._is_video_file(self.target_path):
			cap = cv2.VideoCapture(self.target_path)
			total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
			if total > 15:
				cap.set(cv2.CAP_PROP_POS_FRAMES, min(total // 4, 60))
			ok, frame = cap.read()
			cap.release()
			if not ok or frame is None:
				QMessageBox.warning(self, 'Lỗi đọc video', 'Không trích xuất được khung hình từ video đích.')
				return
		else:
			frame = cv2_imread_unicode(self.target_path)
			if frame is None:
				QMessageBox.warning(self, 'Lỗi đọc ảnh', 'Không đọc được ảnh đích.')
				return

		pix = cv_frame_to_pixmap(frame, 680, 520)
		dlg = QDialog(self)
		dlg.setWindowTitle('Kéo chuột khoanh nhiều vùng che/xóa (Logo, Watermark, Phụ đề gốc)')
		dlg.setStyleSheet(FLUENT_DARK_QSS)
		vlay = QVBoxLayout(dlg)

		info_lbl = QLabel(
			'Kéo chuột trái vẽ vùng mới • Click vào vùng để chọn (viền cam) rồi bấm "Xóa vùng chọn" / phím Delete • Hoặc bấm nút × đỏ ở góc từng khung.'
		)
		info_lbl.setProperty('class', 'Muted')
		info_lbl.setWordWrap(True)
		vlay.addWidget(info_lbl)

		canvas = RegionSelectCanvas(pix, self._cover_regions)
		canvas_row = QHBoxLayout()
		canvas_row.addStretch()
		canvas_row.addWidget(canvas)
		canvas_row.addStretch()
		vlay.addLayout(canvas_row)

		btn_row = QHBoxLayout()
		btn_auto_det = QPushButton('Tự động quét chữ && logo')
		btn_auto_det.setProperty('class', 'SecondaryBtn')

		btn_b18 = QPushButton('+ Dải dưới 18%')
		btn_b18.setProperty('class', 'SecondaryBtn')
		btn_b18.clicked.connect(lambda: canvas.add_norm_box((0.04, 0.78, 0.92, 0.18)))

		btn_del_sel = QPushButton('Xóa vùng chọn')
		btn_del_sel.setProperty('class', 'DangerBtn')
		btn_del_sel.clicked.connect(canvas.remove_selected_box)

		btn_clear = QPushButton('Xóa hết')
		btn_clear.setProperty('class', 'SecondaryBtn')
		btn_clear.clicked.connect(canvas.clear_boxes)

		btn_ok = QPushButton(f'Áp dụng ({len(self._cover_regions)} vùng)')
		btn_ok.setProperty('class', 'PrimaryBtn')
		btn_cancel = QPushButton('Hủy')
		btn_cancel.setProperty('class', 'SecondaryBtn')

		canvas.regions_changed.connect(lambda boxes: btn_ok.setText(f'Áp dụng ({len(boxes)} vùng)'))
		canvas.selection_changed.connect(
			lambda idx: btn_del_sel.setText(f'Xóa vùng #{idx + 1}' if idx >= 0 else 'Xóa vùng chọn')
		)

		active_dproc: List[Optional[QProcess]] = [None]
		dlg_closed = [False]

		def _run_dlg_detect() -> None:
			self._kill_process_tree(active_dproc[0])
			btn_auto_det.setEnabled(False)
			btn_auto_det.setText('Đang quét...')
			fd, j_out = tempfile.mkstemp(prefix='df_detdlg_', suffix='.json')
			os.close(fd)
			dproc = QProcess(dlg)
			dproc.setWorkingDirectory(str(BASE_DIR))
			active_dproc[0] = dproc

			def _det_done(code: int, _st) -> None:
				if dlg_closed[0]:
					try:
						os.remove(j_out)
					except OSError:
						pass
					return
				btn_auto_det.setEnabled(True)
				btn_auto_det.setText('Tự động quét chữ && logo')
				if code == 0 and os.path.isfile(j_out):
					try:
						raw_list = json.loads(Path(j_out).read_text(encoding='utf-8'))
						boxes = [tuple(float(x) for x in b) for b in raw_list if len(b) == 4]
						if boxes:
							canvas.clear_boxes()
							for b in boxes:
								canvas.add_norm_box(b)
						else:
							QMessageBox.information(dlg, 'Kết quả quét', 'Không phát hiện thêm chữ hoặc logo tĩnh nào.')
					except Exception as exc:
						QMessageBox.warning(dlg, 'Lỗi quét', str(exc))
				try:
					os.remove(j_out)
				except OSError:
					pass

			dproc.finished.connect(_det_done)
			dproc.start(
				sys.executable,
				[str(BASE_DIR / 'subtitle_processor.py'), '--action', 'detect-regions', '--input', self.target_path, '--output', j_out],
			)

		def _on_dlg_closed(_res: int) -> None:
			dlg_closed[0] = True
			self._kill_process_tree(active_dproc[0])

		dlg.finished.connect(_on_dlg_closed)
		btn_auto_det.clicked.connect(_run_dlg_detect)

		btn_row.addWidget(btn_auto_det)
		btn_row.addWidget(btn_b18)
		btn_row.addWidget(btn_del_sel)
		btn_row.addWidget(btn_clear)
		btn_row.addStretch()
		btn_row.addWidget(btn_cancel)
		btn_row.addWidget(btn_ok)
		vlay.addLayout(btn_row)

		btn_cancel.clicked.connect(dlg.reject)

		def _accept() -> None:
			chosen = canvas.get_norm_boxes()
			if not chosen:
				QMessageBox.warning(dlg, 'Chưa có vùng che', 'Vui lòng kéo chuột chọn ít nhất 1 vùng trên khung hình.')
				return
			self._cover_regions = chosen
			self.btn_pick_cover_region.setText(f'Chọn vùng che ({len(chosen)})')
			if self.combo_cover_mode.currentData() == 'none':
				idx = self.combo_cover_mode.findData('blur')
				if idx >= 0:
					self.combo_cover_mode.setCurrentIndex(idx)
			self.log_box.appendPlainText(f'Đã chọn {len(chosen)} vùng che: {chosen}')
			dlg.accept()

		btn_ok.clicked.connect(_accept)
		dlg.exec()
		dlg.deleteLater()

	def _start_media_job(self) -> None:
		if not self.target_path or not os.path.isfile(self.target_path):
			QMessageBox.warning(self, 'Thiếu thông tin', 'Vui lòng chọn Ảnh hoặc Video đích.')
			return

		out_path = self.txt_output.text().strip()
		if not out_path:
			QMessageBox.warning(self, 'Thiếu thông tin', 'Vui lòng nhập đường dẫn lưu kết quả.')
			return

		is_video = self._is_video_file(self.target_path)
		do_face = self.chk_step_face.isChecked()
		do_voice = self.chk_step_voice.isChecked() and is_video
		do_sub = self.chk_step_sub.isChecked() and (is_video or self.combo_cover_mode.currentData() != 'none')

		if not (do_face or do_voice or do_sub):
			QMessageBox.warning(self, 'Chưa chọn thao tác', 'Vui lòng tích chọn ít nhất 1 bước (1. Ghép mặt, 2. Đổi giọng hoặc 3. Phụ đề / Che chữ).')
			return

		if do_face and not self._multi_face_mappings and (not self.source_path or not os.path.isfile(self.source_path)):
			QMessageBox.warning(self, 'Thiếu thông tin', 'Vui lòng chọn Ảnh khuôn mặt mẫu (Nguồn) hoặc cấu hình "Ghép nhiều mặt" cho bước 1.')
			return

		voice_mode = self.combo_voice_mode.currentData()
		if do_voice:
			if voice_mode == 'original':
				QMessageBox.information(self, 'Chưa chọn giọng mới', 'Bạn đang tích bước "2. Đổi giọng" — vui lòng chọn giọng mới ở mục Giọng nói (Video) hoặc bỏ tích bước 2.')
				return
			if voice_mode == 'replace_audio':
				audio_path = self.txt_audio_replace.text().strip()
				if not audio_path or not os.path.isfile(audio_path):
					QMessageBox.warning(self, 'Thiếu file âm thanh', 'Vui lòng chọn file âm thanh thay thế (.mp3, .wav, .m4a...) hợp lệ.')
					return
			if voice_mode == 'vieneu_clone':
				ref_path = self.txt_clone_ref.text().strip()
				if not ref_path or not os.path.isfile(ref_path):
					QMessageBox.warning(self, 'Thiếu file giọng mẫu', 'Vui lòng chọn file âm thanh hoặc video mẫu (3-5 giây) để nhái giọng.')
					return

		if do_sub and not self._needs_subtitle_step():
			QMessageBox.information(self, 'Chưa cấu hình phụ đề / che chữ', 'Bạn đang tích bước "3. Phụ đề / Che chữ" — vui lòng tích "Phụ đề khớp tiếng" hoặc chọn kiểu "Che phụ đề gốc".')
			return

		# Ensure no leftover background helper processes steal CPU during media job
		self._stop_voice_preview()
		self._kill_process_tree(self.transcribe_process)
		self._kill_process_tree(self._detect_cover_proc)

		self.output_path = out_path
		self._step_queue = []
		if do_face:
			self._step_queue.append('face')
		if do_voice:
			self._step_queue.append('voice')
		if do_sub:
			self._step_queue.append('sub')

		face_path, _, _ = self._get_stage_paths(out_path, voice_mode)
		self._current_face_output = face_path if is_video else out_path

		# Determine starting video when skipping face swap
		if not do_face:
			if os.path.isfile(out_path) and not do_voice:
				self._current_stage_video = out_path
			elif self.chk_reuse_face.isChecked() and os.path.isfile(face_path):
				self._current_stage_video = face_path
			else:
				self._current_stage_video = self.target_path
		else:
			self._current_stage_video = self.target_path

		step_names = {'face': '1. Ghép mặt', 'voice': '2. Đổi giọng', 'sub': '3. Phụ đề / Che chữ'}
		plan_str = ' → '.join(step_names[s] for s in self._step_queue)
		self.log_box.clear()
		self.log_box.appendPlainText(f'Trình tự thực hiện: {plan_str}')
		self._run_next_pipeline_step()

	def _run_next_pipeline_step(self) -> None:
		if not self._step_queue:
			self._finalize_media_success()
			return

		step = self._step_queue.pop(0)
		is_video = self._is_video_file(self.target_path)

		if step == 'face':
			face_out = self._current_face_output
			# Reuse existing face video only if user checked reuse AND there are more steps queued after face
			if is_video and self._step_queue and self.chk_reuse_face.isChecked() and os.path.isfile(face_out):
				self.log_box.appendPlainText(f'Bỏ qua bước 1 (dùng lại bản ghép mặt đã có): {face_out}')
				self._current_stage_video = face_out
				self._run_next_pipeline_step()
				return
			self._launch_face_swap_process(face_out)
			return

		if step == 'voice':
			if not self._apply_voice_postprocess(source_video=self._current_stage_video):
				self._set_media_buttons_running(False)
				self._step_queue.clear()
			return

		if step == 'sub':
			if not self._apply_subtitle_postprocess(source_video=self._current_stage_video):
				self._set_media_buttons_running(False)
				self._step_queue.clear()
			return

	def _clear_multi_face_mappings(self) -> None:
		self._multi_face_mappings = []
		if hasattr(self, 'btn_multi_face'):
			self.btn_multi_face.setText('Ghép nhiều mặt')
		if self._multi_face_thumb_dir and os.path.isdir(self._multi_face_thumb_dir):
			shutil.rmtree(self._multi_face_thumb_dir, ignore_errors=True)
		self._multi_face_thumb_dir = ''

	def _open_multi_face_dialog(self) -> None:
		if not self.target_path or not os.path.isfile(self.target_path):
			QMessageBox.warning(self, 'Chưa có Ảnh / Video đích', 'Vui lòng chọn Ảnh hoặc Video đích ở mục 2 trước khi quét nhiều khuôn mặt.')
			return

		dlg = QDialog(self)
		dlg.setWindowTitle('Ghép nhiều khuôn mặt — Gán ảnh riêng cho từng nhân vật')
		dlg.resize(680, 480)
		dlg.setStyleSheet(FLUENT_DARK_QSS)
		vlay = QVBoxLayout(dlg)

		info_lbl = QLabel(
			'Mỗi nhân vật được phát hiện bên dưới có thể gán 1 ảnh khuôn mặt thay thế riêng.\n'
			'Nhân vật nào để trống sẽ giữ nguyên khuôn mặt gốc.'
		)
		info_lbl.setProperty('class', 'Muted')
		vlay.addWidget(info_lbl)

		scroll = QScrollArea()
		scroll.setWidgetResizable(True)
		scroll.setStyleSheet('QScrollArea { border: 1px solid #223047; border-radius: 8px; background: #0B0F18; }')
		container = QWidget()
		list_lay = QVBoxLayout(container)
		list_lay.setSpacing(10)
		list_lay.setContentsMargins(10, 10, 10, 10)
		scroll.setWidget(container)
		vlay.addWidget(scroll, 1)

		status_lbl = QLabel('Đang quét khuôn mặt trên ảnh / video đích...')
		status_lbl.setProperty('class', 'Muted')
		vlay.addWidget(status_lbl)

		btn_row = QHBoxLayout()
		btn_rescan = QPushButton('Quét lại')
		btn_rescan.setProperty('class', 'SecondaryBtn')
		btn_clear_all = QPushButton('Bỏ chế độ nhiều mặt')
		btn_clear_all.setProperty('class', 'SecondaryBtn')
		btn_cancel = QPushButton('Đóng')
		btn_cancel.setProperty('class', 'SecondaryBtn')
		btn_save = QPushButton('Áp dụng')
		btn_save.setProperty('class', 'PrimaryBtn')
		btn_row.addWidget(btn_rescan)
		btn_row.addWidget(btn_clear_all)
		btn_row.addStretch()
		btn_row.addWidget(btn_cancel)
		btn_row.addWidget(btn_save)
		vlay.addLayout(btn_row)

		row_widgets: List[dict] = []
		existing_by_key = {(m['frame'], m['position']): m['source'] for m in self._multi_face_mappings}

		def _populate(items: List[dict]) -> None:
			while list_lay.count():
				child = list_lay.takeAt(0)
				if child.widget():
					child.widget().deleteLater()
			row_widgets.clear()

			if not items:
				empty_lbl = QLabel('Không phát hiện khuôn mặt nào trong ảnh / video đích.')
				empty_lbl.setProperty('class', 'Muted')
				list_lay.addWidget(empty_lbl)
				list_lay.addStretch()
				return

			for it in items:
				card = QFrame()
				card.setProperty('class', 'Card')
				hl = QHBoxLayout(card)
				hl.setContentsMargins(10, 8, 10, 8)
				hl.setSpacing(10)

				thumb_lbl = QLabel()
				thumb_lbl.setFixedSize(68, 68)
				thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
				thumb_lbl.setStyleSheet('border: 1px solid #2A3B57; border-radius: 8px; background: #0A0D14;')
				if os.path.isfile(it.get('thumb', '')):
					px = QPixmap(it['thumb']).scaled(64, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
					thumb_lbl.setPixmap(px)

				meta_lbl = QLabel(f"Nhân vật #{it['id']}\nKhung #{it['frame']} · Vị trí #{it['position'] + 1}")
				meta_lbl.setFixedWidth(125)
				meta_lbl.setStyleSheet('font-weight: 600; color: #E2E8F0; font-size: 12px;')

				txt_src = QLineEdit()
				txt_src.setPlaceholderText('Để trống = giữ nguyên mặt gốc')
				prev_src = existing_by_key.get((it['frame'], it['position']), '')
				if prev_src:
					txt_src.setText(prev_src)

				btn_pick = QPushButton('Chọn ảnh')
				btn_pick.setProperty('class', 'SecondaryBtn')
				btn_del = QPushButton('Xóa')
				btn_del.setProperty('class', 'SecondaryBtn')

				def _make_pick(le: QLineEdit):
					def _do():
						p, _ = QFileDialog.getOpenFileName(dlg, 'Chọn ảnh khuôn mặt thay thế', '', 'Ảnh (*.jpg *.jpeg *.png *.webp *.bmp)')
						if p:
							le.setText(p)
					return _do

				btn_pick.clicked.connect(_make_pick(txt_src))
				btn_del.clicked.connect(txt_src.clear)

				hl.addWidget(thumb_lbl)
				hl.addWidget(meta_lbl)
				hl.addWidget(txt_src, 1)
				hl.addWidget(btn_pick)
				hl.addWidget(btn_del)
				list_lay.addWidget(card)

				row_widgets.append({'item': it, 'edit': txt_src})
			list_lay.addStretch()

		active_sproc: List[Optional[QProcess]] = [None]
		mf_closed = [False]

		def _run_scan() -> None:
			self._kill_process_tree(active_sproc[0])
			btn_rescan.setEnabled(False)
			btn_save.setEnabled(False)
			status_lbl.setText('Đang dùng AI quét tất cả các khuôn mặt trong ảnh / video đích...')
			if self._multi_face_thumb_dir and os.path.isdir(self._multi_face_thumb_dir):
				shutil.rmtree(self._multi_face_thumb_dir, ignore_errors=True)
			tdir = tempfile.mkdtemp(prefix='df_mfthumbs_')
			self._multi_face_thumb_dir = tdir
			fd, j_out = tempfile.mkstemp(prefix='df_mfscan_', suffix='.json')
			os.close(fd)

			sproc = QProcess(dlg)
			sproc.setWorkingDirectory(str(BASE_DIR))
			sproc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
			active_sproc[0] = sproc

			def _scan_done(code: int, _st) -> None:
				if mf_closed[0]:
					try:
						os.remove(j_out)
					except OSError:
						pass
					return
				btn_rescan.setEnabled(True)
				btn_save.setEnabled(True)
				if code == 0 and os.path.isfile(j_out):
					try:
						items = json.loads(Path(j_out).read_text(encoding='utf-8'))
						status_lbl.setText(f'Đã tìm thấy {len(items)} nhân vật khác nhau.')
						_populate(items)
					except Exception as exc:
						status_lbl.setText(f'Lỗi đọc kết quả quét: {exc}')
				else:
					status_lbl.setText('Không thể quét khuôn mặt trên tệp này.')
				try:
					os.remove(j_out)
				except OSError:
					pass

			sproc.finished.connect(_scan_done)
			sproc.start(
				sys.executable,
				[
					str(BASE_DIR / 'multi_face_scanner.py'),
					'--input',
					self.target_path,
					'--output',
					j_out,
					'--thumb-dir',
					tdir,
					'--provider',
					str(self.combo_provider.currentData() or self.default_provider),
				],
			)

		def _on_mf_closed(_res: int) -> None:
			mf_closed[0] = True
			self._kill_process_tree(active_sproc[0])

		dlg.finished.connect(_on_mf_closed)
		btn_rescan.clicked.connect(_run_scan)
		btn_cancel.clicked.connect(dlg.reject)

		def _clear_and_close() -> None:
			self._clear_multi_face_mappings()
			self.log_box.appendPlainText('Đã chuyển về chế độ ghép 1 khuôn mặt mặc định.')
			dlg.accept()

		def _save_and_close() -> None:
			mappings: List[dict] = []
			for rw in row_widgets:
				src_p = rw['edit'].text().strip()
				if src_p and os.path.isfile(src_p):
					it = rw['item']
					mappings.append({
						'id': it['id'],
						'frame': it['frame'],
						'position': it['position'],
						'source': src_p,
					})
			self._multi_face_mappings = mappings
			if mappings:
				self.btn_multi_face.setText(f'Ghép nhiều mặt ({len(mappings)})')
				self.chk_step_face.setChecked(True)
				self.log_box.appendPlainText(f'Đã cấu hình ghép {len(mappings)} khuôn mặt khác nhau.')
			else:
				self.btn_multi_face.setText('Ghép nhiều mặt')
			dlg.accept()

		btn_clear_all.clicked.connect(_clear_and_close)
		btn_save.clicked.connect(_save_and_close)
		QTimer.singleShot(120, _run_scan)
		dlg.exec()
		dlg.deleteLater()

	def _launch_face_swap_process(self, face_target_out: str) -> None:
		self._multi_face_prev_temp = ''
		if self._multi_face_mappings:
			self._multi_face_queue = list(self._multi_face_mappings)
			self._multi_face_total = len(self._multi_face_queue)
			self._launch_next_multi_face_pass(self.target_path, face_target_out)
			return

		self._multi_face_queue = []
		self._multi_face_total = 0
		self._multi_face_cur_out = face_target_out
		self._start_single_facefusion_pass(
			source_img=self.source_path,
			target_media=self.target_path,
			output_media=face_target_out,
			ref_frame=None,
			ref_pos=None,
			label='Bước 1 (Ghép khuôn mặt)',
		)

	def _launch_next_multi_face_pass(self, current_input: str, final_face_out: str) -> None:
		item = self._multi_face_queue.pop(0)
		pass_num = self._multi_face_total - len(self._multi_face_queue)
		if self._multi_face_queue:
			p = Path(final_face_out)
			pass_out = str(p.with_name(f'{p.stem}__mf_pass_{pass_num}{p.suffix}'))
		else:
			pass_out = final_face_out
		self._multi_face_cur_out = pass_out
		self._start_single_facefusion_pass(
			source_img=item['source'],
			target_media=current_input,
			output_media=pass_out,
			ref_frame=item['frame'],
			ref_pos=item['position'],
			label=f"Bước 1 (Ghép nhiều mặt — Nhân vật {pass_num}/{self._multi_face_total})",
		)

	def _start_single_facefusion_pass(
		self,
		source_img: str,
		target_media: str,
		output_media: str,
		ref_frame: Optional[int],
		ref_pos: Optional[int],
		label: str,
	) -> None:
		is_video = self._is_video_file(target_media)
		processors = ['face_swapper']
		if self.chk_enhance.isChecked():
			processors.append('face_enhancer')

		provider = self.combo_provider.currentData()
		dist = f'{self.slider_dist.value() / 100:.2f}'

		pixel_boost = '512x512' if self.media_preset == 'high' else '256x256'
		video_quality = '95' if self.media_preset == 'high' else '80'
		thread_count = '2'

		args = [
			str(BASE_DIR / 'facefusion.py'),
			'headless-run',
			'--source-paths',
			source_img,
			'--target-path',
			target_media,
			'--output-path',
			output_media,
			'--processors',
			*processors,
			'--face-swapper-pixel-boost',
			pixel_boost,
			'--output-video-quality',
			video_quality,
			'--reference-face-distance',
			dist,
			'--execution-providers',
			provider,
			'--execution-thread-count',
			thread_count,
			'--video-memory-strategy',
			'moderate',
		]
		if ref_frame is not None and ref_pos is not None:
			args.extend([
				'--face-selector-mode',
				'reference',
				'--face-selector-order',
				'left-right',
				'--reference-frame-number',
				str(ref_frame),
				'--reference-face-position',
				str(ref_pos),
			])
		if is_video:
			args.extend(['--output-audio-encoder', 'aac'])
		if self.chk_clean_mask.isChecked():
			mask_types = ['box', 'occlusion', 'region'] if self.media_preset == 'high' else ['box', 'occlusion']
			args.extend([
				'--face-mask-types',
				*mask_types,
				'--face-mask-blur',
				'0.5',
			])

		self.log_box.appendPlainText(f'{label} — Phần cứng: {provider.upper()}...')
		self.progress_bar.setRange(0, 0)
		self.lbl_progress_stage.setText(f'{label}...')
		self.lbl_progress_pct.setText('...')
		self._set_media_buttons_running(True)

		self.process = QProcess(self)
		self.process.setWorkingDirectory(str(BASE_DIR))
		self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
		self.process.readyReadStandardOutput.connect(self._on_process_output)
		self.process.finished.connect(self._on_process_finished)
		self.process.start(sys.executable, args)

	def _stop_media_job(self) -> None:
		self._step_queue.clear()
		self._multi_face_queue.clear()
		if self.process and self.process.state() != QProcess.ProcessState.NotRunning:
			self._kill_process_tree(self.process)
			self.log_box.appendPlainText('Đã dừng tác vụ theo yêu cầu người dùng.')
		if self.audio_process and self.audio_process.state() != QProcess.ProcessState.NotRunning:
			self._kill_process_tree(self.audio_process)
			self._cleanup_temp_audio()
			self.log_box.appendPlainText('Đã dừng tác vụ xử lý giọng nói.')
		if self.subtitle_process and self.subtitle_process.state() != QProcess.ProcessState.NotRunning:
			self._kill_process_tree(self.subtitle_process)
			self._cleanup_temp_subtitle()
			self.log_box.appendPlainText('Đã dừng tác vụ phụ đề / che chữ gốc.')
		self._kill_process_tree(self.transcribe_process)
		self._kill_process_tree(self._detect_cover_proc)

	def _on_voice_mode_changed(self) -> None:
		mode = self.combo_voice_mode.currentData()
		is_ai_voice = self._is_ai_voice_mode(mode)
		self.voice_replace_row.setVisible(mode == 'replace_audio')
		self.vieneu_preset_row.setVisible(mode == 'vieneu_preset')
		self.vieneu_clone_row.setVisible(mode == 'vieneu_clone')
		self.ai_voice_row.setVisible(is_ai_voice or (hasattr(self, 'chk_add_subtitle') and self.chk_add_subtitle.isChecked()))
		if hasattr(self, 'chk_step_voice'):
			self.chk_step_voice.setChecked(mode != 'original')
		if not is_ai_voice:
			self.spin_speed.blockSignals(True)
			self.spin_speed.setValue(0)
			self.spin_speed.blockSignals(False)
		self.spin_speed.setEnabled(is_ai_voice)

	def _reset_ai_script(self) -> None:
		self._custom_ai_script = ''
		if hasattr(self, 'lbl_ai_script_status'):
			self.lbl_ai_script_status.setText('Tự động nhận diện lời nói & căn khớp thời gian theo video gốc')
			self.btn_reset_ai_script.setVisible(False)

	def _write_temp_ai_script(self) -> str:
		self._cleanup_temp_script()
		if not self._custom_ai_script.strip():
			return ''
		fd, p = tempfile.mkstemp(prefix='df_aiscript_', suffix='.txt')
		os.close(fd)
		Path(p).write_text(self._custom_ai_script, encoding='utf-8')
		self._pending_script_temp = p
		return p

	def _cleanup_temp_script(self) -> None:
		if self._pending_script_temp and os.path.isfile(self._pending_script_temp):
			try:
				os.remove(self._pending_script_temp)
			except OSError:
				pass
		self._pending_script_temp = ''

	def _open_ai_script_editor(self) -> None:
		if not self.target_path or not os.path.isfile(self.target_path) or not self._is_video_file(self.target_path):
			QMessageBox.warning(self, 'Chưa có Video đích', 'Vui lòng chọn Video cần ghép (Đích) ở mục 2 trước.')
			return

		dlg = QDialog(self)
		dlg.setWindowTitle('Chép & Chỉnh sửa lời thoại khớp thời gian Video')
		dlg.resize(680, 450)
		dlg.setStyleSheet(FLUENT_DARK_QSS)
		vlay = QVBoxLayout(dlg)

		hint = QLabel(
			'Chọn ngôn ngữ gốc của video (hoặc để Tự động) và tùy chọn Dịch sang Tiếng Việt / Giữ nguyên.\n'
			'Bạn có thể sửa lại từ ngữ cho chuẩn xác, giữ nguyên mốc [giây] để giọng đọc & phụ đề khớp khẩu hình.'
		)
		hint.setProperty('class', 'Muted')
		hint.setWordWrap(True)
		vlay.addWidget(hint)

		lang_row = QHBoxLayout()
		lang_row.addWidget(QLabel('Ngôn ngữ gốc:'))
		cb_src_lang = QComboBox()
		for lbl, code in (
			('Tự động nhận diện', 'auto'),
			('Tiếng Việt', 'vi'),
			('Tiếng Khmer (Campuchia)', 'km'),
			('Tiếng Trung', 'zh'),
			('Tiếng Anh', 'en'),
			('Tiếng Nhật', 'ja'),
			('Tiếng Hàn', 'ko'),
			('Tiếng Thái', 'th'),
			('Tiếng Lào', 'lo'),
			('Tiếng Pháp', 'fr'),
		):
			cb_src_lang.addItem(lbl, code)
		idx_src = cb_src_lang.findData(self._source_lang)
		if idx_src >= 0:
			cb_src_lang.setCurrentIndex(idx_src)

		lang_row.addWidget(cb_src_lang)
		lang_row.addSpacing(10)
		lang_row.addWidget(QLabel('Dịch lời:'))
		cb_trans_to = QComboBox()
		for lbl, code in (
			('Không dịch (Giữ nguyên)', 'none'),
			('Dịch sang Tiếng Việt', 'vi'),
			('Dịch sang Tiếng Anh', 'en'),
		):
			cb_trans_to.addItem(lbl, code)
		idx_tr = cb_trans_to.findData(self._translate_to)
		if idx_tr >= 0:
			cb_trans_to.setCurrentIndex(idx_tr)

		btn_trans_now = QPushButton('Dịch lời hiện tại')
		btn_trans_now.setProperty('class', 'SecondaryBtn')

		lang_row.addWidget(cb_trans_to)
		lang_row.addWidget(btn_trans_now)
		vlay.addLayout(lang_row)

		editor = QPlainTextEdit()
		editor.setPlaceholderText('Ví dụ:\n[0.00 - 3.82] Có con chim vành khuyên nhỏ\n[4.08 - 5.30] Dáng trông thật ngoan ngoãn quá...')
		initial_script = self._custom_ai_script
		if not initial_script.strip():
			out_hint = self.txt_output.text().strip() or self.target_path
			_, saved_tr, _ = self._get_stage_paths(out_hint, self.combo_voice_mode.currentData() or 'ai_vi_hoaimy')
			if os.path.isfile(saved_tr):
				try:
					initial_script = Path(saved_tr).read_text(encoding='utf-8', errors='replace').strip()
				except OSError:
					pass
		editor.setPlainText(initial_script)
		vlay.addWidget(editor, 1)

		status_lbl = QLabel('')
		status_lbl.setProperty('class', 'Muted')
		vlay.addWidget(status_lbl)

		btn_row = QHBoxLayout()
		btn_auto = QPushButton('Tự động chép lời từ Video')
		btn_auto.setProperty('class', 'SecondaryBtn')
		btn_save = QPushButton('Lưu lời thoại')
		btn_save.setProperty('class', 'PrimaryBtn')
		btn_cancel = QPushButton('Đóng')
		btn_cancel.setProperty('class', 'SecondaryBtn')
		btn_row.addWidget(btn_auto)
		btn_row.addStretch()
		btn_row.addWidget(btn_cancel)
		btn_row.addWidget(btn_save)
		vlay.addLayout(btn_row)

		dlg_closed = [False]
		cur_json_out = ['']

		def _run_transcribe() -> None:
			self._kill_process_tree(self.transcribe_process)
			btn_auto.setEnabled(False)
			btn_trans_now.setEnabled(False)
			btn_auto.setText('Đang nhận diện lời...')
			status_lbl.setText('Đang trích xuất âm thanh & nạp mô hình nhận diện...')
			fd, json_out = tempfile.mkstemp(prefix='df_stt_', suffix='.json')
			os.close(fd)
			cur_json_out[0] = json_out
			proc = QProcess(dlg)
			proc.setWorkingDirectory(str(BASE_DIR))
			proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
			out_buf = ['']

			def _on_tr_out() -> None:
				if dlg_closed[0]:
					return
				raw = bytes(proc.readAllStandardOutput()).decode('utf-8', errors='replace')
				out_buf[0] += raw
				lines = out_buf[0].splitlines(keepends=True)
				if lines and not lines[-1].endswith(('\n', '\r')):
					out_buf[0] = lines.pop()
				else:
					out_buf[0] = ''
				for ln in lines:
					clean = ln.strip()
					if clean.startswith('PROGRESS:'):
						m = re.match(r'^PROGRESS:\s*(\d+)\s*\|\s*(.+)$', clean)
						if m:
							pct_i = int(m.group(1))
							msg_s = m.group(2).strip()
							btn_auto.setText(f'Đang chép lời... {pct_i}%')
							status_lbl.setText(f'{pct_i}% — {msg_s}')

			def _done(code: int, _st) -> None:
				if dlg_closed[0]:
					try:
						os.remove(json_out)
					except OSError:
						pass
					return
				btn_auto.setEnabled(True)
				btn_trans_now.setEnabled(True)
				btn_auto.setText('Tự động chép lời từ Video')
				if code == 0 and os.path.isfile(json_out):
					try:
						items = json.loads(Path(json_out).read_text(encoding='utf-8'))
						lines = [f"[{it['start']:.2f} - {it['end']:.2f}] {it['text']}" for it in items]
						editor.setPlainText('\n'.join(lines))
						status_lbl.setText(f'Đã nhận diện xong {len(items)} câu thoại.')
					except Exception as exc:
						status_lbl.setText(f'Lỗi đọc dữ liệu: {exc}')
						QMessageBox.warning(dlg, 'Lỗi đọc dữ liệu', str(exc))
				else:
					status_lbl.setText('Không tách được lời nói từ video này.')
					QMessageBox.warning(dlg, 'Không nhận diện được', 'Không tách được lời nói từ video này.')
				try:
					os.remove(json_out)
				except OSError:
					pass

			proc.readyReadStandardOutput.connect(_on_tr_out)
			proc.finished.connect(_done)
			proc.start(
				sys.executable,
				[
					str(BASE_DIR / 'ai_voice_dubber.py'),
					'--action',
					'transcribe',
					'--input',
					self.target_path,
					'--output',
					json_out,
					'--source-lang',
					str(cb_src_lang.currentData()),
					'--translate-to',
					str(cb_trans_to.currentData()),
				],
			)
			self.transcribe_process = proc

		active_tproc: List[Optional[QProcess]] = [None]

		def _run_translate_now() -> None:
			cur_txt = editor.toPlainText().strip()
			if not cur_txt:
				QMessageBox.information(dlg, 'Chưa có lời thoại', 'Vui lòng chép hoặc nhập lời thoại trước khi dịch.')
				return
			self._kill_process_tree(active_tproc[0])
			target_lang = str(cb_trans_to.currentData())
			if target_lang == 'none':
				target_lang = 'vi'
				idx_vi = cb_trans_to.findData('vi')
				if idx_vi >= 0:
					cb_trans_to.setCurrentIndex(idx_vi)
			btn_trans_now.setEnabled(False)
			btn_auto.setEnabled(False)
			btn_trans_now.setText('Đang dịch...')
			status_lbl.setText('Đang dịch lời thoại sang ngôn ngữ đích...')
			fd1, in_tmp = tempfile.mkstemp(prefix='df_trin_', suffix='.txt')
			os.close(fd1)
			fd2, out_tmp = tempfile.mkstemp(prefix='df_trout_', suffix='.txt')
			os.close(fd2)
			Path(in_tmp).write_text(cur_txt, encoding='utf-8')
			tproc = QProcess(dlg)
			tproc.setWorkingDirectory(str(BASE_DIR))
			active_tproc[0] = tproc

			def _tdone(code: int, _st) -> None:
				if dlg_closed[0]:
					for fp in (in_tmp, out_tmp):
						try:
							os.remove(fp)
						except OSError:
							pass
					return
				btn_trans_now.setEnabled(True)
				btn_auto.setEnabled(True)
				btn_trans_now.setText('Dịch lời hiện tại')
				if code == 0 and os.path.isfile(out_tmp):
					translated = Path(out_tmp).read_text(encoding='utf-8', errors='replace').strip()
					if translated:
						editor.setPlainText(translated)
						status_lbl.setText('Đã dịch xong lời thoại.')
				else:
					status_lbl.setText('Không thể dịch lời thoại hiện tại.')
					QMessageBox.warning(dlg, 'Lỗi dịch', 'Không thể dịch lời thoại hiện tại. Hãy kiểm tra kết nối mạng.')
				for fp in (in_tmp, out_tmp):
					try:
						os.remove(fp)
					except OSError:
						pass

			tproc.finished.connect(_tdone)
			tproc.start(
				sys.executable,
				[
					str(BASE_DIR / 'ai_voice_dubber.py'),
					'--action',
					'translate-script',
					'--script-file',
					in_tmp,
					'--output',
					out_tmp,
					'--source-lang',
					str(cb_src_lang.currentData()),
					'--translate-to',
					target_lang,
				],
			)

		def _on_script_dlg_closed(_res: int) -> None:
			dlg_closed[0] = True
			self._kill_process_tree(self.transcribe_process)
			self._kill_process_tree(active_tproc[0])
			if cur_json_out[0] and os.path.isfile(cur_json_out[0]):
				try:
					os.remove(cur_json_out[0])
				except OSError:
					pass

		dlg.finished.connect(_on_script_dlg_closed)
		btn_auto.clicked.connect(_run_transcribe)
		btn_trans_now.clicked.connect(_run_translate_now)
		btn_cancel.clicked.connect(dlg.reject)

		def _save() -> None:
			self._source_lang = str(cb_src_lang.currentData())
			self._translate_to = str(cb_trans_to.currentData())
			txt = editor.toPlainText().strip()
			self._custom_ai_script = txt
			if txt:
				line_cnt = len([ln for ln in txt.splitlines() if ln.strip()])
				self.lbl_ai_script_status.setText(f'Đang dùng lời thoại đã chỉnh sửa ({line_cnt} dòng khớp thời gian)')
				self.btn_reset_ai_script.setVisible(True)
			else:
				self._reset_ai_script()
			dlg.accept()

		btn_save.clicked.connect(_save)
		if not initial_script.strip():
			QTimer.singleShot(150, _run_transcribe)
		dlg.exec()
		dlg.deleteLater()

	def _pick_replace_audio(self) -> None:
		path, _ = QFileDialog.getOpenFileName(
			self,
			'Chọn file âm thanh thay thế',
			'',
			'Âm thanh (*.mp3 *.wav *.m4a *.aac *.ogg *.flac);;Tất cả (*.*)',
		)
		if path:
			self.txt_audio_replace.setText(path)

	def _pick_clone_ref_audio(self) -> None:
		path, _ = QFileDialog.getOpenFileName(
			self,
			'Chọn file giọng mẫu (3-5 giây)',
			'',
			'Âm thanh & Video (*.wav *.mp3 *.m4a *.aac *.ogg *.flac *.mp4 *.mkv *.mov);;Tất cả (*.*)',
		)
		if path:
			self.txt_clone_ref.setText(path)

	@staticmethod
	def _is_video_file(path: str) -> bool:
		return Path(path).suffix.lower() in ('.mp4', '.mkv', '.avi', '.mov', '.webm')

	@staticmethod
	def _get_ffmpeg_executable() -> Optional[str]:
		local_ffmpeg = BASE_DIR / 'bin' / 'ffmpeg.exe'
		if local_ffmpeg.is_file():
			return str(local_ffmpeg)
		return shutil.which('ffmpeg')

	@staticmethod
	def _get_ffprobe_executable() -> Optional[str]:
		local_ffprobe = BASE_DIR / 'bin' / 'ffprobe.exe'
		if local_ffprobe.is_file():
			return str(local_ffprobe)
		return shutil.which('ffprobe')

	def _video_has_audio(self, video_path: str) -> bool:
		ffprobe = self._get_ffprobe_executable()
		if not ffprobe:
			return True
		try:
			res = subprocess.run(
				[ffprobe, '-v', 'error', '-select_streams', 'a', '-show_entries', 'stream=index', '-of', 'csv=p=0', video_path],
				capture_output=True,
				text=True,
				timeout=10,
			)
			return bool(res.stdout.strip())
		except Exception:
			return True

	def _stop_voice_preview(self) -> None:
		self._voice_preview_timer.stop()
		try:
			winsound.PlaySound(None, winsound.SND_PURGE)
		except Exception:
			pass
		if self.voice_preview_process and self.voice_preview_process.state() != QProcess.ProcessState.NotRunning:
			self._kill_process_tree(self.voice_preview_process)
		if self._voice_preview_wav and os.path.isfile(self._voice_preview_wav):
			try:
				os.remove(self._voice_preview_wav)
			except OSError:
				pass
		self._voice_preview_wav = ''
		if hasattr(self, 'btn_preview_voice'):
			self.btn_preview_voice.setEnabled(True)
			self.btn_preview_voice.setText('Nghe thử')

	def _toggle_voice_preview(self) -> None:
		if self.btn_preview_voice.text() == 'Dừng nghe':
			self._stop_voice_preview()
			return

		mode = self.combo_voice_mode.currentData()
		if mode == 'mute':
			QMessageBox.information(self, 'Tắt tiếng gốc', 'Đang chọn chế độ Tắt tiếng gốc (Mute) nên video sẽ không có âm thanh.')
			return

		if mode == 'replace_audio':
			input_media = self.txt_audio_replace.text().strip()
			if not input_media or not os.path.isfile(input_media):
				QMessageBox.warning(self, 'Thiếu file âm thanh', 'Vui lòng chọn file âm thanh thay thế trước khi nghe thử.')
				return
		else:
			input_media = self.target_path
			if not input_media or not os.path.isfile(input_media) or not self._is_video_file(input_media):
				QMessageBox.warning(self, 'Chưa có Video đích', 'Vui lòng chọn Video cần ghép (Đích) ở mục 2 để nghe thử giọng.')
				return
			if not self._video_has_audio(input_media):
				QMessageBox.warning(self, 'Không có âm thanh', 'Video đích này không có kênh âm thanh gốc để nghe thử.')
				return

		ffmpeg_bin = self._get_ffmpeg_executable()
		if not ffmpeg_bin:
			QMessageBox.warning(self, 'Thiếu FFmpeg', 'Không tìm thấy ffmpeg.exe để tạo đoạn nghe thử.')
			return

		self._stop_voice_preview()
		fd, wav_path = tempfile.mkstemp(prefix='df_voice_prev_', suffix='.wav')
		os.close(fd)
		self._voice_preview_wav = wav_path

		self.btn_preview_voice.setEnabled(False)
		self.btn_preview_voice.setText('Đang tạo...')
		self.voice_preview_process = QProcess(self)
		self.voice_preview_process.setWorkingDirectory(str(BASE_DIR))
		self.voice_preview_process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
		self.voice_preview_process.finished.connect(self._on_voice_preview_ready)

		if self._is_ai_voice_mode(mode):
			if mode == 'vieneu_clone':
				ref_path = self.txt_clone_ref.text().strip()
				if not ref_path or not os.path.isfile(ref_path):
					self._stop_voice_preview()
					QMessageBox.warning(self, 'Thiếu file giọng mẫu', 'Vui lòng chọn file giọng mẫu (3-5 giây) trước khi nghe thử.')
					return
			dub_args = [
				str(BASE_DIR / 'ai_voice_dubber.py'),
				'--action',
				'preview',
				'--input',
				input_media,
				'--output',
				wav_path,
				'--voice',
				mode,
				'--speed',
				str(self.spin_speed.value()),
				'--duration',
				'9',
				'--source-lang',
				self._source_lang,
				'--translate-to',
				self._translate_to,
			]
			if mode == 'vieneu_preset':
				dub_args.extend(['--vieneu-voice', str(self.combo_vieneu_voice.currentData())])
			elif mode == 'vieneu_clone':
				dub_args.extend(['--ref-audio', self.txt_clone_ref.text().strip()])
			script_tmp = self._write_temp_ai_script()
			if script_tmp:
				dub_args.extend(['--script-file', script_tmp])
			self.voice_preview_process.start(sys.executable, dub_args)
			return

		args: List[str] = ['-y', '-t', '8', '-i', input_media, '-vn']
		args.extend(['-ar', '44100', '-ac', '2', '-c:a', 'pcm_s16le', wav_path])
		self.voice_preview_process.start(ffmpeg_bin, args)

	def _on_voice_preview_ready(self, exit_code: int, _exit_status) -> None:
		self._cleanup_temp_script()
		if exit_code == 0 and self._voice_preview_wav and os.path.isfile(self._voice_preview_wav) and os.path.getsize(self._voice_preview_wav) > 44:
			self.btn_preview_voice.setEnabled(True)
			self.btn_preview_voice.setText('Dừng nghe')
			try:
				winsound.PlaySound(self._voice_preview_wav, winsound.SND_FILENAME | winsound.SND_ASYNC)
				preview_ms = 9500
				try:
					with wave.open(self._voice_preview_wav, 'rb') as wf:
						preview_ms = max(2000, int((wf.getnframes() / max(1, wf.getframerate())) * 1000) + 400)
				except Exception:
					pass
				self._voice_preview_timer.start(preview_ms)
			except Exception as exc:
				self._stop_voice_preview()
				QMessageBox.warning(self, 'Lỗi phát âm thanh', f'Không thể phát đoạn nghe thử: {exc}')
		else:
			detail = ''
			if self.voice_preview_process:
				detail = bytes(self.voice_preview_process.readAllStandardOutput()).decode('utf-8', errors='replace').strip()
			self._stop_voice_preview()
			msg = 'Không trích xuất được âm thanh để nghe thử.'
			if detail:
				msg += f'\n\nChi tiết: {detail[-300:]}'
			QMessageBox.warning(self, 'Lỗi nghe thử', msg)

	def _cleanup_temp_audio(self) -> None:
		self._cleanup_temp_script()
		if self._pending_audio_temp and os.path.isfile(self._pending_audio_temp):
			try:
				os.remove(self._pending_audio_temp)
			except OSError:
				pass
		self._pending_audio_temp = ''

	def _apply_voice_postprocess(self, source_video: Optional[str] = None) -> bool:
		mode = self.combo_voice_mode.currentData()
		input_video = source_video or self.output_path
		if not self._is_video_file(input_video) or mode == 'original':
			return False

		ffmpeg_bin = self._get_ffmpeg_executable()
		if not ffmpeg_bin:
			self.log_box.appendPlainText('Cảnh báo: Không tìm thấy ffmpeg.exe để xử lý giọng nói, giữ nguyên âm thanh gốc.')
			return False

		out_p = Path(self.output_path)
		temp_out = str(out_p.with_name(f'{out_p.stem}__voice_tmp{out_p.suffix}'))
		self._pending_audio_temp = temp_out
		_, transcript_path, voice_wav_path = self._get_stage_paths(self.output_path, mode)

		run_prog = ffmpeg_bin
		cmd_args: List[str] = ['-y', '-i', input_video]
		if self._is_ai_voice_mode(mode):
			if not self._video_has_audio(input_video) and not self._custom_ai_script.strip() and not os.path.isfile(transcript_path):
				self.log_box.appendPlainText('Video đích không có kênh âm thanh gốc để nhận diện lời nói.')
				self._cleanup_temp_audio()
				return False
			speed_val = self.spin_speed.value()
			run_prog = sys.executable
			cmd_args = [
				str(BASE_DIR / 'ai_voice_dubber.py'),
				'--action',
				'mux',
				'--input',
				input_video,
				'--output',
				temp_out,
				'--voice',
				mode,
				'--speed',
				str(speed_val),
				'--save-transcript',
				transcript_path,
				'--save-voice-wav',
				voice_wav_path,
				'--source-lang',
				self._source_lang,
				'--translate-to',
				self._translate_to,
			]
			if mode == 'vieneu_preset':
				cmd_args.extend(['--vieneu-voice', str(self.combo_vieneu_voice.currentData())])
			elif mode == 'vieneu_clone':
				cmd_args.extend(['--ref-audio', self.txt_clone_ref.text().strip()])
			script_tmp = self._write_temp_ai_script()
			if script_tmp:
				cmd_args.extend(['--script-file', script_tmp])
		elif mode == 'mute':
			cmd_args.extend(['-c:v', 'copy', '-an', '-movflags', '+faststart', temp_out])
		elif mode == 'replace_audio':
			audio_file = self.txt_audio_replace.text().strip()
			if not audio_file or not os.path.isfile(audio_file):
				self._cleanup_temp_audio()
				return False
			cmd_args.extend(['-i', audio_file, '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', '-shortest', temp_out])
		else:
			self._cleanup_temp_audio()
			return False

		self.progress_bar.setRange(0, 0)
		self.lbl_progress_stage.setText('Giai đoạn 2-4: Đang tách lời, tạo giọng & ghép video...')
		self.lbl_progress_pct.setText('...')
		self._set_media_buttons_running(True)
		speed_note = ''
		if self._is_ai_voice_mode(mode) and self.spin_speed.value() != 0:
			speed_note = f' (Tốc độ: {self.spin_speed.value():+d}%)'
		self.log_box.appendPlainText(f'Đang áp dụng giọng nói: {self.combo_voice_mode.currentText()}{speed_note}...')

		self.audio_process = QProcess(self)
		self.audio_process.setWorkingDirectory(str(BASE_DIR))
		self.audio_process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
		self._audio_out_buf = ''
		if self._is_ai_voice_mode(mode):
			self.audio_process.readyReadStandardOutput.connect(self._on_ai_voice_output)
		self.audio_process.finished.connect(self._on_audio_process_finished)
		self.audio_process.start(run_prog, cmd_args)
		return True

	def _consume_progress_output(self, raw: str, buf_attr: str) -> None:
		buf = getattr(self, buf_attr, '') + raw
		lines = buf.splitlines(keepends=True)
		if lines and not lines[-1].endswith(('\n', '\r')):
			setattr(self, buf_attr, lines.pop())
		else:
			setattr(self, buf_attr, '')
		for line in lines:
			clean = line.strip()
			if not clean:
				continue
			m = re.match(r'^PROGRESS:\s*(\d+)\s*\|\s*(.+)$', clean)
			if m:
				pct = max(0, min(100, int(m.group(1))))
				stage_txt = m.group(2).strip()
				if self.progress_bar.maximum() == 0:
					self.progress_bar.setRange(0, 100)
				self.progress_bar.setValue(pct)
				self.lbl_progress_stage.setText(stage_txt)
				self.lbl_progress_pct.setText(f'{pct}%')
			else:
				self.log_box.appendPlainText(clean)

	def _on_ai_voice_output(self) -> None:
		if not self.audio_process:
			return
		raw = bytes(self.audio_process.readAllStandardOutput()).decode('utf-8', errors='replace')
		self._consume_progress_output(raw, '_audio_out_buf')

	def _cleanup_temp_subtitle(self) -> None:
		self._cleanup_temp_script()
		if self._pending_sub_temp and os.path.isfile(self._pending_sub_temp):
			try:
				os.remove(self._pending_sub_temp)
			except OSError:
				pass
		self._pending_sub_temp = ''

	def _apply_subtitle_postprocess(self, source_video: Optional[str] = None) -> bool:
		if not self._needs_subtitle_step():
			return False
		input_video = source_video or self.output_path
		if not input_video or not os.path.isfile(input_video):
			return False

		out_p = Path(self.output_path)
		temp_out = str(out_p.with_name(f'{out_p.stem}__sub_tmp{out_p.suffix}'))
		self._pending_sub_temp = temp_out
		_, transcript_path, _ = self._get_stage_paths(self.output_path, self.combo_voice_mode.currentData() or 'original')
		base = out_p.stem[:-7] if out_p.stem.endswith('_ketqua') else out_p.stem
		srt_path = str(out_p.with_name(f'{base}.srt'))
		box_str = ';'.join(','.join(f'{v:.4f}' for v in b) for b in self._cover_regions)

		cmd_args = [
			str(BASE_DIR / 'subtitle_processor.py'),
			'--input',
			input_video,
			'--output',
			temp_out,
			'--sub-style',
			str(self.combo_sub_style.currentData()),
			'--sub-position',
			str(self.combo_sub_pos.currentData()),
			'--cover-mode',
			str(self.combo_cover_mode.currentData()),
			'--cover-box',
			box_str,
			'--save-transcript',
			transcript_path,
			'--save-srt',
			srt_path,
			'--source-lang',
			self._source_lang,
			'--translate-to',
			self._translate_to,
		]
		if self.chk_add_subtitle.isChecked():
			cmd_args.append('--add-subtitle')
		script_tmp = self._write_temp_ai_script()
		if script_tmp:
			cmd_args.extend(['--script-file', script_tmp])

		self.progress_bar.setRange(0, 0)
		self.lbl_progress_stage.setText('Đang tạo phụ đề & che chữ gốc...')
		self.lbl_progress_pct.setText('...')
		self._set_media_buttons_running(True)

		self.subtitle_process = QProcess(self)
		self.subtitle_process.setWorkingDirectory(str(BASE_DIR))
		self.subtitle_process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
		self._sub_out_buf = ''
		self.subtitle_process.readyReadStandardOutput.connect(self._on_subtitle_output)
		self.subtitle_process.finished.connect(self._on_subtitle_process_finished)
		self.subtitle_process.start(sys.executable, cmd_args)
		return True

	def _on_subtitle_output(self) -> None:
		if not self.subtitle_process:
			return
		raw = bytes(self.subtitle_process.readAllStandardOutput()).decode('utf-8', errors='replace')
		self._consume_progress_output(raw, '_sub_out_buf')

	def _on_subtitle_process_finished(self, exit_code: int, _exit_status) -> None:
		self._cleanup_temp_script()
		self._set_media_buttons_running(False)
		self.progress_bar.setRange(0, 100)
		if exit_code == 0 and self._pending_sub_temp and os.path.isfile(self._pending_sub_temp):
			try:
				os.replace(self._pending_sub_temp, self.output_path)
				self._pending_sub_temp = ''
				self._current_stage_video = self.output_path
				self.log_box.appendPlainText('Đã hoàn tất bước 3 (Phụ đề / Che chữ gốc)!')
			except OSError as exc:
				self._cleanup_temp_subtitle()
				self.log_box.appendPlainText(f'Không thể ghi đè file kết quả sau khi tạo phụ đề: {exc}')
			self._run_next_pipeline_step()
		else:
			self._step_queue.clear()
			err_out = ''
			if self.subtitle_process:
				err_out = bytes(self.subtitle_process.readAllStandardOutput()).decode('utf-8', errors='replace').strip()
			self._cleanup_temp_subtitle()
			self.lbl_progress_stage.setText('Bước 3 có lỗi (Video bước trước vẫn được giữ nguyên)')
			if err_out:
				self.log_box.appendPlainText(f'Lỗi xử lý phụ đề (mã {exit_code}): {err_out[-400:]}')
			else:
				self.log_box.appendPlainText(f'Xử lý phụ đề kết thúc với mã: {exit_code}.')
			self.btn_open_folder.setEnabled(True)

	def _on_audio_process_finished(self, exit_code: int, _exit_status) -> None:
		self._cleanup_temp_script()
		self._set_media_buttons_running(False)
		self.progress_bar.setRange(0, 100)
		if exit_code == 0 and self._pending_audio_temp and os.path.isfile(self._pending_audio_temp):
			try:
				os.replace(self._pending_audio_temp, self.output_path)
				self._pending_audio_temp = ''
				self._current_stage_video = self.output_path
				self.log_box.appendPlainText('Đã hoàn tất bước 2 (Đổi giọng nói)!')
			except OSError as exc:
				self._cleanup_temp_audio()
				self.log_box.appendPlainText(f'Không thể ghi đè file kết quả sau khi đổi giọng: {exc}')
			self._run_next_pipeline_step()
		else:
			self._step_queue.clear()
			err_out = ''
			if self.audio_process:
				err_out = bytes(self.audio_process.readAllStandardOutput()).decode('utf-8', errors='replace').strip()
			self._cleanup_temp_audio()
			self.lbl_progress_stage.setText('Bước 2 có lỗi (Bản ghép mặt vẫn được giữ nguyên)')
			if err_out:
				self.log_box.appendPlainText(f'Lỗi xử lý giọng nói (mã {exit_code}): {err_out[-400:]}')
			else:
				self.log_box.appendPlainText(f'Xử lý giọng nói kết thúc với mã: {exit_code}.')
			self.btn_open_folder.setEnabled(True)

	def _finalize_media_success(self) -> None:
		self.progress_bar.setValue(100)
		self.lbl_progress_stage.setText('Hoàn tất xử lý!')
		self.lbl_progress_pct.setText('100%')
		self.btn_open_result.setEnabled(True)
		self.btn_open_folder.setEnabled(True)
		self.log_box.appendPlainText(f'Hoàn tất! Đang tự động mở file: {self.output_path}')
		self._open_output_file()

	def _on_process_output(self) -> None:
		if not self.process:
			return
		stage_map = {
			'analysing': 'Đang phân tích khuôn mặt',
			'đang phân tích': 'Đang phân tích khuôn mặt',
			'extracting': 'Đang tách khung hình',
			'đang tách': 'Đang tách khung hình',
			'processing': 'Đang ghép khuôn mặt',
			'đang xử lý': 'Đang ghép khuôn mặt',
			'merging': 'Đang hoàn thiện xuất file',
			'đang ghép': 'Đang hoàn thiện xuất file',
		}
		raw = bytes(self.process.readAllStandardOutput()).decode('utf-8', errors='replace')
		for line in raw.replace('\r', '\n').splitlines():
			clean = line.strip()
			if not clean:
				continue
			m = re.search(
				r'(analysing|extracting|processing|merging|đang phân tích|đang tách|đang xử lý|đang ghép)[^:]*:\s*(\d+)%',
				clean,
				re.IGNORECASE,
			)
			if m:
				stage_key = m.group(1).lower()
				pct = int(m.group(2))
				stage_label = stage_map.get(stage_key, stage_key)
				if self.progress_bar.maximum() == 0:
					self.progress_bar.setRange(0, 100)
				self.progress_bar.setValue(pct)
				self.lbl_progress_stage.setText(f'{stage_label}...')
				self.lbl_progress_pct.setText(f'{pct}%')
			else:
				self.log_box.appendPlainText(clean)

	def _on_process_finished(self, exit_code: int, _exit_status) -> None:
		self._set_media_buttons_running(False)
		self.progress_bar.setRange(0, 100)
		cur_out = self._multi_face_cur_out or self._current_face_output or self.output_path
		if self._multi_face_prev_temp and os.path.isfile(self._multi_face_prev_temp):
			try:
				os.remove(self._multi_face_prev_temp)
			except OSError:
				pass
			self._multi_face_prev_temp = ''

		if exit_code == 0 and os.path.isfile(cur_out):
			if self._multi_face_queue:
				self._multi_face_prev_temp = cur_out
				self._launch_next_multi_face_pass(cur_out, self._current_face_output or self.output_path)
				return

			face_out = self._current_face_output or self.output_path
			self._current_stage_video = face_out
			self.log_box.appendPlainText(f'Đã hoàn tất bước 1 (Ghép mặt): {face_out}')
			if not self._step_queue:
				if os.path.abspath(face_out) != os.path.abspath(self.output_path):
					try:
						shutil.copy2(face_out, self.output_path)
					except OSError as exc:
						self.log_box.appendPlainText(f'Lỗi sao chép file kết quả: {exc}')
			self._run_next_pipeline_step()
		else:
			self._step_queue.clear()
			self._multi_face_queue.clear()
			self.lbl_progress_stage.setText('Đã dừng / Có lỗi')
			self.log_box.appendPlainText(f'Tiến trình kết thúc với mã: {exit_code}')

	def _open_output_file(self) -> None:
		if self.output_path and os.path.isfile(self.output_path):
			os.startfile(self.output_path)

	def _open_output_folder(self) -> None:
		if self.output_path:
			folder = str(Path(self.output_path).parent)
			if os.path.isdir(folder):
				os.startfile(folder)

	def _select_webcam_preset(self, preset_key: str) -> None:
		self.webcam_preset = preset_key
		self.btn_preset_smooth.setChecked(preset_key == 'smooth')
		self.btn_preset_balanced.setChecked(preset_key == 'balanced')
		self.btn_preset_sharp.setChecked(preset_key == 'sharp')

	def _start_webcam(self) -> None:
		if not self.webcam_source_path or not os.path.isfile(self.webcam_source_path):
			QMessageBox.warning(self, 'Thiếu ảnh mẫu', 'Vui lòng chọn Ảnh khuôn mặt mẫu trước khi bật Camera.')
			return

		if self.webcam_worker and self.webcam_worker.isRunning():
			return

		preset_map = {
			'smooth': ('640x480', False),
			'balanced': ('1280x720', False),
			'sharp': ('1280x720', True),
		}
		res, use_enhancer = preset_map.get(self.webcam_preset, ('640x480', False))
		cam_id = self.combo_cam.currentData()
		use_vcam = self.chk_wc_vcam.isChecked()

		self.wc_progress_bar.setValue(5)
		self.lbl_wc_pct.setText('5%')
		self.lbl_wc_stage.setText('Đang chuẩn bị...')
		self.btn_start_wc.setEnabled(False)
		self.btn_stop_wc.setEnabled(True)
		self.webcam_worker = WebcamWorker(
			source_path=self.webcam_source_path,
			camera_id=cam_id if cam_id is not None else 0,
			resolution=res,
			fps=30,
			use_enhancer=use_enhancer,
			use_virtual_cam=use_vcam,
			mirror=self.chk_wc_mirror.isChecked(),
			show_pip=self.chk_wc_pip.isChecked(),
			bypass_swap=self.btn_bypass_wc.isChecked(),
			provider=self.default_provider,
		)
		self.webcam_worker.frame_ready.connect(self._on_webcam_frame)
		self.webcam_worker.progress_changed.connect(self._on_webcam_progress)
		self.webcam_worker.status_changed.connect(lambda s: self.lbl_webcam_fps.setText(f'FPS: -- | {s}'))
		self.webcam_worker.error_occurred.connect(self._on_webcam_error)
		self.webcam_worker.finished.connect(self._on_webcam_finished)
		self.webcam_worker.start()

	def _toggle_bypass_wc(self, checked: bool) -> None:
		if self.webcam_worker:
			self.webcam_worker.bypass_swap = checked

	def _toggle_mirror_wc(self, checked: bool) -> None:
		if self.webcam_worker:
			self.webcam_worker.mirror = checked

	def _toggle_pip_wc(self, checked: bool) -> None:
		if self.webcam_worker:
			self.webcam_worker.show_pip = checked

	def _on_webcam_progress(self, pct: int, stage: str) -> None:
		self.wc_progress_bar.setValue(pct)
		self.lbl_wc_pct.setText(f'{pct}%')
		self.lbl_wc_stage.setText(stage)

	def _stop_webcam(self) -> None:
		if self.webcam_worker:
			self.webcam_worker.stop()

	def _on_webcam_frame(self, pix: QPixmap, fps: float, vcam_label: str, face_ok: bool) -> None:
		self.webcam_view.setPixmap(pix)
		if self.btn_bypass_wc.isChecked():
			self.lbl_face_lock.setText('● Camera gốc (Đang tạm tắt ghép)')
			self.lbl_face_lock.setStyleSheet('color: #00D4FF; font-weight: 600; font-size: 12px;')
		elif face_ok:
			self.lbl_face_lock.setText('● Đã khóa mặt')
			self.lbl_face_lock.setStyleSheet('color: #A3E635; font-weight: 600; font-size: 12px;')
		else:
			self.lbl_face_lock.setText('● Chưa thấy mặt')
			self.lbl_face_lock.setStyleSheet('color: #FF8A00; font-weight: 600; font-size: 12px;')
		self.lbl_webcam_fps.setText(f'FPS: {fps:.1f} | {self.default_provider.upper()}{vcam_label}')

	def _on_webcam_error(self, msg: str) -> None:
		QMessageBox.critical(self, 'Lỗi Webcam', msg)

	def _on_webcam_finished(self) -> None:
		self.btn_start_wc.setEnabled(True)
		self.btn_stop_wc.setEnabled(False)
		self.wc_progress_bar.setValue(0)
		self.lbl_wc_pct.setText('0%')
		self.lbl_wc_stage.setText('Đã dừng')
		self.lbl_face_lock.setText('● Chờ bật Camera')
		self.lbl_face_lock.setStyleSheet('color: #9CA3AF; font-weight: 600; font-size: 12px;')
		self.lbl_webcam_fps.setText('FPS: -- | Đã dừng')

	def _refresh_system_info(self) -> None:
		ffmpeg_local = BASE_DIR / 'bin' / 'ffmpeg.exe'
		ffmpeg_ok = ffmpeg_local.is_file() or shutil.which('ffmpeg') is not None
		models_dir = BASE_DIR / '.assets' / 'models'
		onnx_files = sorted(p.name for p in models_dir.glob('*.onnx')) if models_dir.is_dir() else []

		lines = [
			f'• Thư mục ứng dụng: {BASE_DIR}',
			f'• Phần cứng mặc định: {self.hardware_label} ({self.default_provider.upper()})',
			f'• ONNX Runtime providers: {", ".join(ort.get_available_providers())}',
			f'• FFmpeg Offline (bin/ffmpeg.exe): {"Sẵn sàng" if ffmpeg_local.is_file() else ("Dùng hệ thống" if ffmpeg_ok else "Thiếu")}',
			f'• Số lượng mô hình AI đã tải sẵn offline: {len(onnx_files)} file (.onnx)',
			'',
			'Danh sách mô hình AI offline:',
			*[f'   - {name}' for name in onnx_files],
		]
		self.sys_summary.setPlainText('\n'.join(lines))

	def closeEvent(self, event) -> None:
		self._stop_voice_preview()
		self._stop_media_job()
		if self.webcam_worker and self.webcam_worker.isRunning():
			self.webcam_worker.stop()
			if not self.webcam_worker.wait(3000):
				self.webcam_worker.terminate()
				self.webcam_worker.wait(1000)
		super().closeEvent(event)


def main() -> None:
	app = QApplication(sys.argv)
	app.setStyle('Fusion')
	icon_path = BASE_DIR / 'app_icon.ico'
	if icon_path.is_file():
		app.setWindowIcon(QIcon(str(icon_path)))
	window = FaceFusionDesktopApp()
	screen = app.primaryScreen()
	if screen is not None and (screen.availableGeometry().width() <= 1366 or screen.availableGeometry().height() <= 768):
		window.showMaximized()
	else:
		window.show()
	if sys.platform.startswith('win'):
		try:
			import ctypes
			ctypes.windll.user32.ShowWindow(int(window.winId()), 5)
		except Exception:
			pass
	window.raise_()
	window.activateWindow()
	exit_code = app.exec()
	os._exit(exit_code)


if __name__ == '__main__':
	main()
