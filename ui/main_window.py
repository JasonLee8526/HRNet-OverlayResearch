# ==============================================================================
# ui/main_window.py
# 功能：PyQt6主窗口，包含4个Tab和图像预览区域
#
# 说明：
#   Tab 1: 几何参数（图像尺寸、框尺寸、偏移、旋转、超采样）
#   Tab 2: 物理退化参数（5种退化因素，各带启用开关和全局/非均匀切换）
#   Tab 3: 生成控制（手动/随机模式、数量、路径、进度条）
#   Tab 4: 模型测试（加载模型、单张/批量测试、结果表格、日志导出）
#
#   左侧为参数面板，右侧为图像预览区和测试结果区
# ==============================================================================

import os
import sys
import json
import time
import numpy as np
import cv2

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QSlider, QDoubleSpinBox, QSpinBox, QCheckBox,
    QPushButton, QGroupBox, QFileDialog, QProgressBar, QComboBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox, QDialog,
    QTextEdit, QSplitter, QScrollArea, QFrame, QLineEdit, QSizePolicy
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSize
from PyQt6.QtGui import QImage, QPixmap, QFont, QColor

from engine.overlay_generator import OverlayImageGenerator
from engine.degradation import get_default_config
from engine.model_tester import ModelTester


# ============================================================================
#  辅助组件：滑块+数值框三联动控件
# ============================================================================

class ParamSlider(QWidget):
    """
    参数滑块组件：标签 + 滑块 + 数值输入框 三联动。

    支持整数和浮点数两种模式。浮点模式下内部用整数滑块模拟，
    通过multiplier参数控制精度（如multiplier=100表示步长0.01）。
    """
    def __init__(self, label, min_val, max_val, default, is_float=True,
                 multiplier=100, suffix="", parent=None):
        super().__init__(parent)
        self.is_float = is_float
        self.multiplier = multiplier if is_float else 1

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # 标签
        self.label = QLabel(label)
        self.label.setFixedWidth(110)
        self.label.setStyleSheet("font-size: 12px;")
        layout.addWidget(self.label)

        # 滑块
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(int(min_val * self.multiplier))
        self.slider.setMaximum(int(max_val * self.multiplier))
        self.slider.setValue(int(default * self.multiplier))
        layout.addWidget(self.slider, 1)

        # 数值框
        if is_float:
            self.spinbox = QDoubleSpinBox()
            self.spinbox.setDecimals(2)
            self.spinbox.setMinimum(min_val)
            self.spinbox.setMaximum(max_val)
            self.spinbox.setSingleStep(1.0 / multiplier)
            self.spinbox.setValue(default)
        else:
            self.spinbox = QSpinBox()
            self.spinbox.setMinimum(int(min_val))
            self.spinbox.setMaximum(int(max_val))
            self.spinbox.setValue(int(default))

        self.spinbox.setFixedWidth(95)
        layout.addWidget(self.spinbox)

        if suffix:
            layout.addWidget(QLabel(suffix))

        # 信号连接：滑块和数值框双向同步
        self.slider.valueChanged.connect(self._slider_changed)
        if is_float:
            self.spinbox.valueChanged.connect(self._spinbox_float_changed)
        else:
            self.spinbox.valueChanged.connect(self._spinbox_int_changed)

    def _slider_changed(self, val):
        self.spinbox.blockSignals(True)
        if self.is_float:
            self.spinbox.setValue(val / self.multiplier)
        else:
            self.spinbox.setValue(val)
        self.spinbox.blockSignals(False)

    def _spinbox_float_changed(self, val):
        self.slider.blockSignals(True)
        self.slider.setValue(int(val * self.multiplier))
        self.slider.blockSignals(False)

    def _spinbox_int_changed(self, val):
        self.slider.blockSignals(True)
        self.slider.setValue(val)
        self.slider.blockSignals(False)

    def value(self):
        if self.is_float:
            return self.spinbox.value()
        else:
            return int(self.spinbox.value())

    def setValue(self, val):
        self.spinbox.setValue(val)

    def setEnabled(self, enabled):
        super().setEnabled(enabled)
        self.slider.setEnabled(enabled)
        self.spinbox.setEnabled(enabled)
        self.label.setEnabled(enabled)


# ============================================================================
#  退化参数组：每种退化因素一个GroupBox
# ============================================================================

class DegradationGroup(QGroupBox):
    """单个退化因素的参数组，含启用开关和全局/非均匀切换"""

    def __init__(self, title, parent=None):
        super().__init__(title, parent)
        self.setCheckable(True)
        self.setChecked(False)
        self.setStyleSheet("""
            QGroupBox { font-weight: bold; font-size: 12px;
                        border: 1px solid #ccc; border-radius: 4px;
                        margin-top: 8px; padding-top: 16px; }
            QGroupBox::title { subcontrol-origin: margin;
                               subcontrol-position: top left;
                               padding: 0 4px; }
        """)
        self.params_layout = QVBoxLayout(self)
        self.params_layout.setSpacing(4)
        self.params_layout.setContentsMargins(8, 4, 8, 4)
        self.param_widgets = {}
        self.spatial_widgets = []  # 非均匀模式独有的控件

    def add_param(self, key, label, min_val, max_val, default,
                  is_float=True, multiplier=100):
        widget = ParamSlider(label, min_val, max_val, default,
                             is_float=is_float, multiplier=multiplier)
        self.params_layout.addWidget(widget)
        self.param_widgets[key] = widget
        return widget

    def add_spatial_toggle(self):
        """添加全局/非均匀切换"""
        self.spatial_check = QCheckBox("启用空间非均匀模式")
        self.spatial_check.setStyleSheet("font-size: 11px; color: #C00000;")
        self.params_layout.addWidget(self.spatial_check)
        self.spatial_check.toggled.connect(self._on_spatial_toggled)

    def add_spatial_param(self, key, label, min_val, max_val, default,
                          is_float=True, multiplier=100):
        widget = ParamSlider(label, min_val, max_val, default,
                             is_float=is_float, multiplier=multiplier)
        widget.setVisible(False)
        self.params_layout.addWidget(widget)
        self.param_widgets[key] = widget
        self.spatial_widgets.append(widget)
        return widget

    def _on_spatial_toggled(self, checked):
        for w in self.spatial_widgets:
            w.setVisible(checked)

    def get_spatial_enabled(self):
        return hasattr(self, 'spatial_check') and self.spatial_check.isChecked()


# ============================================================================
#  后台生成线程
# ============================================================================

class GenerationThread(QThread):
    """后台批量生成线程，避免阻塞GUI"""
    progress = pyqtSignal(int, int, object)  # current, total, image
    finished = pyqtSignal(dict)  # metadata
    error = pyqtSignal(str)

    def __init__(self, generator, output_dir, count, config=None,
                 random_ranges=None):
        super().__init__()
        self.generator = generator
        self.output_dir = output_dir
        self.count = count
        self.config = config
        self.random_ranges = random_ranges

    def run(self):
        try:
            def callback(cur, total, img):
                self.progress.emit(cur, total, img)

            metadata = self.generator.generate_batch_v2(
                self.output_dir, self.count,
                config=self.config,
                random_ranges=self.random_ranges,
                progress_callback=callback
            )
            self.finished.emit(metadata)
        except Exception as e:
            # 记录完整堆栈到日志（线程中的异常不会被sys.excepthook捕获）
            try:
                from engine.error_logger import log_exception
                log_exception(e, context=f"GenerationThread.run 输出={self.output_dir}")
            except Exception:
                pass
            self.error.emit(str(e))


class TestThread(QThread):
    """后台批量测试线程"""
    progress = pyqtSignal(int, int)
    finished = pyqtSignal(list, dict)
    error = pyqtSignal(str)

    def __init__(self, tester, data_dir):
        super().__init__()
        self.tester = tester
        self.data_dir = data_dir

    def run(self):
        try:
            results, summary = self.tester.test_batch(
                self.data_dir,
                progress_callback=lambda c, t: self.progress.emit(c, t)
            )
            self.finished.emit(results, summary)
        except Exception as e:
            try:
                from engine.error_logger import log_exception
                log_exception(e, context=f"TestThread.run 数据={self.data_dir}")
            except Exception:
                pass
            self.error.emit(str(e))


class CsvTestThread(QThread):
    """后台CSV参数表导入测试线程"""
    progress = pyqtSignal(int, int)
    finished = pyqtSignal(list, dict)
    error = pyqtSignal(str)

    def __init__(self, tester, csv_path, save_images_dir=None):
        super().__init__()
        self.tester = tester
        self.csv_path = csv_path
        self.save_images_dir = save_images_dir

    def run(self):
        try:
            results, summary = self.tester.test_batch_from_csv(
                self.csv_path,
                progress_callback=lambda c, t: self.progress.emit(c, t),
                save_images_dir=self.save_images_dir
            )
            self.finished.emit(results, summary)
        except Exception as e:
            try:
                from engine.error_logger import log_exception
                log_exception(e, context=f"CsvTestThread.run CSV={self.csv_path}")
            except Exception:
                pass
            self.error.emit(str(e))


class XieBatchThread(QThread):
    """后台线程：用谢子苗方法批量测试metadata.json目录"""
    progress = pyqtSignal(int, int)
    finished = pyqtSignal(list, dict)
    error = pyqtSignal(str)

    def __init__(self, data_dir, image_size, outer_half, inner_half,
                 use_equalize_hist=False):
        super().__init__()
        self.data_dir = data_dir
        self.image_size = image_size
        self.outer_half = outer_half
        self.inner_half = inner_half
        self.use_equalize_hist = use_equalize_hist

    def run(self):
        try:
            from engine.xie_sigmoid_method import test_batch_xie
            results, summary = test_batch_xie(
                self.data_dir, self.image_size, self.outer_half, self.inner_half,
                use_equalize_hist=self.use_equalize_hist,
                progress_callback=lambda c, t: self.progress.emit(c, t)
            )
            self.finished.emit(results, summary)
        except Exception as e:
            try:
                from engine.error_logger import log_exception
                log_exception(e, context=f"XieBatchThread.run 数据={self.data_dir}")
            except Exception:
                pass
            self.error.emit(str(e))


class XieCsvTestThread(QThread):
    """后台线程：用谢子苗方法从CSV参数表导入测试"""
    progress = pyqtSignal(int, int)
    finished = pyqtSignal(list, dict)
    error = pyqtSignal(str)

    def __init__(self, csv_path, image_size, outer_half, inner_half,
                 use_equalize_hist=False, save_images_dir=None):
        super().__init__()
        self.csv_path = csv_path
        self.image_size = image_size
        self.outer_half = outer_half
        self.inner_half = inner_half
        self.use_equalize_hist = use_equalize_hist
        self.save_images_dir = save_images_dir

    def run(self):
        try:
            from engine.xie_sigmoid_method import test_batch_from_csv_xie
            results, summary = test_batch_from_csv_xie(
                self.csv_path, self.image_size, self.outer_half, self.inner_half,
                use_equalize_hist=self.use_equalize_hist,
                progress_callback=lambda c, t: self.progress.emit(c, t),
                save_images_dir=self.save_images_dir
            )
            self.finished.emit(results, summary)
        except Exception as e:
            try:
                from engine.error_logger import log_exception
                log_exception(e, context=f"XieCsvTestThread.run CSV={self.csv_path}")
            except Exception:
                pass
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("套刻印记仿真图像生成工具 v1.0")
        self.setMinimumSize(1200, 750)

        self.generator = OverlayImageGenerator()
        self.tester = ModelTester()
        self.gen_thread = None
        self.test_thread = None
        self.csv_test_thread = None
        self.xie_thread = None
        self.last_test_results = None
        self.last_test_summary = None

        self._init_ui()

    def _init_ui(self):
        """构建完整的UI布局"""
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setSpacing(6)
        main_layout.setContentsMargins(6, 6, 6, 6)

        # ===== 左侧：参数面板（TabWidget） =====
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("QTabBar::tab { min-width: 80px; padding: 6px 12px; }")
        left_layout.addWidget(self.tabs)

        # 创建4个Tab
        self._create_geometry_tab()
        self._create_degradation_tab()
        self._create_generation_tab()
        self._create_test_tab()

        # ===== 右侧：预览区域 + 测试结果 =====
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        # 图像预览
        preview_group = QGroupBox("图像预览")
        preview_layout = QVBoxLayout(preview_group)
        self.preview_label = QLabel("点击「预览」按钮生成图像")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(300, 300)
        self.preview_label.setStyleSheet(
            "background: #f0f0f0; border: 1px solid #ccc; border-radius: 4px;"
        )
        preview_layout.addWidget(self.preview_label)

        self.preview_info = QLabel("")
        self.preview_info.setStyleSheet(
            "font-size: 11px; color: #444; "
            "background: #f8f8f8; border: 1px solid #e0e0e0; "
            "border-radius: 3px; padding: 4px;"
        )
        self.preview_info.setWordWrap(True)
        self.preview_info.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        preview_layout.addWidget(self.preview_info)
        right_layout.addWidget(preview_group, 3)

        # 测试结果区
        result_group = QGroupBox("测试结果")
        result_layout = QVBoxLayout(result_group)
        self.result_table = QTableWidget()
        self.result_table.setColumnCount(7)
        self.result_table.setHorizontalHeaderLabels([
            "文件名", "真实dx", "真实dy", "预测dx", "预测dy", "误差dx", "误差dy"
        ])
        self.result_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.result_table.horizontalHeader().setStretchLastSection(True)
        # 垂直滚动条：常驻显示，逐像素滚动，方便鼠标拖动
        self.result_table.setVerticalScrollMode(
            QTableWidget.ScrollMode.ScrollPerPixel
        )
        self.result_table.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOn
        )
        # 水平滚动条：按需显示，逐像素滚动
        self.result_table.setHorizontalScrollMode(
            QTableWidget.ScrollMode.ScrollPerPixel
        )
        self.result_table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        # 统一使用全局样式（main_gui.py中定义），仅调整字号
        # 注意：不在这里设置background或color，否则会覆盖表头的深色样式
        self.result_table.setStyleSheet(
            "QTableWidget { font-size: 11px; }"
            "QScrollBar:vertical {"
            "    width: 14px;"
            "    background: #F0F0F0;"
            "    border-radius: 7px;"
            "    margin: 2px 2px 2px 2px;"
            "}"
            "QScrollBar::handle:vertical {"
            "    background: #A0A0A0;"
            "    border-radius: 6px;"
            "    min-height: 28px;"
            "}"
            "QScrollBar::handle:vertical:hover {"
            "    background: #6A6A6A;"
            "}"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {"
            "    height: 0px;"
            "}"
        )
        # 确保表头使用我们定义的样式（避免被原生主题覆盖）
        self.result_table.horizontalHeader().setStyleSheet(
            "QHeaderView::section { background: #2B579A; color: white; "
            "font-weight: bold; padding: 6px 4px; border: none; "
            "border-right: 1px solid #1A4078; border-bottom: 2px solid #1A4078; }"
        )
        result_layout.addWidget(self.result_table)

        self.summary_label = QLabel("")
        self.summary_label.setStyleSheet(
            "font-size: 12px; font-weight: bold; padding: 4px;"
        )
        result_layout.addWidget(self.summary_label)

        # 统计信息标签（总条数、超出阈值、通过率）
        self.stats_label = QLabel("")
        self.stats_label.setStyleSheet(
            "font-size: 11px; color: #333; padding: 4px; "
            "background: #f0f7ff; border: 1px solid #cce0f0; "
            "border-radius: 3px;"
        )
        self.stats_label.setWordWrap(True)
        self.stats_label.setVisible(False)
        result_layout.addWidget(self.stats_label)

        right_layout.addWidget(result_group, 2)

        # 表格行选择联动预览（在result_table创建后连接信号）
        self.result_table.currentCellChanged.connect(self._on_result_row_changed)

        # 使用Splitter让左右可调整
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([480, 700])
        main_layout.addWidget(splitter)

    # ====================================================================
    #  Tab 1: 几何参数
    # ====================================================================
    def _create_geometry_tab(self):
        tab = QWidget()
        scroll = QScrollArea()
        scroll.setWidget(tab)
        scroll.setWidgetResizable(True)
        self.tabs.addTab(scroll, "几何参数")

        layout = QVBoxLayout(tab)
        layout.setSpacing(4)

        self.geo_params = {}
        params_def = [
            ("image_size", "图像尺寸", 64, 512, 128, False, 1),
            ("outer_half", "外框半边长", 10, 80, 40, False, 1),
            ("inner_half", "内框半边长", 5, 40, 20, False, 1),
            ("shift_x", "X偏移量", -3.0, 3.0, 0.0, True, 100),
            ("shift_y", "Y偏移量", -3.0, 3.0, 0.0, True, 100),
            ("rotation_deg", "旋转角度", -5.0, 5.0, 0.0, True, 100),
            # 超采样倍率范围10~50：值越大亚像素精度越高、边缘越锐利，
            # 但内存和耗时按S²增长。默认30平衡了质量和性能。
            ("supersample", "超采样倍率", 10, 50, 30, False, 1),
        ]

        group = QGroupBox("几何参数设置")
        g_layout = QVBoxLayout(group)
        for key, label, lo, hi, default, is_f, mult in params_def:
            w = ParamSlider(label, lo, hi, default, is_float=is_f, multiplier=mult)
            g_layout.addWidget(w)
            self.geo_params[key] = w
        layout.addWidget(group)

        # ----- 基础光学PSF（物理必需的最小模糊） -----
        # 原理说明：任何真实光学系统都有非零的点扩散函数(PSF)。
        # 在仿真中加一个sigma≈0.6的小高斯能消除INTER_AREA下采样
        # 在斜边上的阶梯伪影，使旋转图像看起来平滑连续。
        # 若关闭此项，旋转+偏移的图像会出现"厚过渡带重影"（下采样几何伪影）。
        psf_group = QGroupBox("基础光学PSF（推荐保持启用）")
        psf_group.setCheckable(True)
        psf_group.setChecked(True)
        psf_group.setStyleSheet("""
            QGroupBox { font-weight: bold; font-size: 12px;
                        border: 1px solid #ccc; border-radius: 4px;
                        margin-top: 8px; padding-top: 16px; color: #555; }
            QGroupBox::title { subcontrol-origin: margin;
                               subcontrol-position: top left;
                               padding: 0 4px; }
        """)
        psf_layout = QVBoxLayout(psf_group)
        psf_layout.setContentsMargins(8, 4, 8, 4)

        # sigma滑块
        self.base_psf_sigma = ParamSlider("PSF sigma", 0.0, 2.0, 0.6,
                                          is_float=True, multiplier=100)
        psf_layout.addWidget(self.base_psf_sigma)

        # 说明文本
        psf_info = QLabel(
            "说明：模拟真实光学的固有模糊。关闭后旋转图像\n"
            "将出现下采样几何伪影（斜边锯齿/重影）。"
        )
        psf_info.setStyleSheet("font-size: 10px; color: #888; padding: 2px 4px;")
        psf_info.setWordWrap(True)
        psf_layout.addWidget(psf_info)

        self.base_psf_group = psf_group
        layout.addWidget(psf_group)

        # 快速预览按钮
        btn_preview = QPushButton("预览当前参数")
        btn_preview.setStyleSheet(
            "QPushButton { background: #2B579A; color: white; padding: 8px; "
            "border-radius: 4px; font-weight: bold; }"
            "QPushButton:hover { background: #3A6BC5; }"
        )
        btn_preview.clicked.connect(self._on_preview)
        layout.addWidget(btn_preview)

        layout.addStretch()

    # ====================================================================
    #  Tab 2: 物理退化参数
    # ====================================================================
    def _create_degradation_tab(self):
        tab = QWidget()
        scroll = QScrollArea()
        scroll.setWidget(tab)
        scroll.setWidgetResizable(True)
        self.tabs.addTab(scroll, "物理退化")

        layout = QVBoxLayout(tab)
        layout.setSpacing(6)

        # --- 非对称光学模糊 ---
        self.blur_group = DegradationGroup("非对称光学模糊")
        self.blur_group.add_param("blur_sigma_x", "Sigma X", 0.0, 3.0, 0.8)
        self.blur_group.add_param("blur_sigma_y", "Sigma Y", 0.0, 3.0, 1.5)
        self.blur_group.add_param("blur_theta", "旋转角度θ", 0.0, 180.0, 0.0)
        self.blur_group.add_spatial_toggle()
        self.blur_group.add_spatial_param("blur_gradient_strength", "变化强度", 0.0, 2.0, 0.5)

        # 方向选择（单独添加）
        dir_layout = QHBoxLayout()
        dir_layout.addWidget(QLabel("    变化方向:"))
        self.blur_dir_combo = QComboBox()
        self.blur_dir_combo.addItems(["X", "Y", "Radial"])
        self.blur_dir_combo.setVisible(False)
        dir_layout.addWidget(self.blur_dir_combo)
        dir_layout.addStretch()
        self.blur_group.params_layout.addLayout(dir_layout)
        self.blur_group.spatial_check.toggled.connect(
            lambda c: self.blur_dir_combo.setVisible(c)
        )
        layout.addWidget(self.blur_group)

        # --- 层间差异化离焦 ---
        self.defocus_group = DegradationGroup("层间差异化离焦")
        self.defocus_group.add_param("outer_defocus_sigma", "外框离焦σ", 0.0, 3.0, 0.3)
        self.defocus_group.add_param("inner_defocus_sigma", "内框离焦σ", 0.0, 3.0, 1.5)
        self.defocus_group.add_spatial_toggle()
        self.defocus_group.add_spatial_param("defocus_gradient_strength", "变化强度", 0.0, 2.0, 0.5)
        layout.addWidget(self.defocus_group)

        # --- 层间对比度差异 ---
        self.contrast_group = DegradationGroup("层间对比度差异")
        self.contrast_group.setChecked(True)  # 默认启用
        self.contrast_group.add_param("bg_gray", "背景灰度", 100, 240, 200, False, 1)
        self.contrast_group.add_param("outer_contrast", "外框对比度", 20, 200, 100, False, 1)
        self.contrast_group.add_param("inner_contrast", "内框对比度", 0, 200, 40, False, 1)
        layout.addWidget(self.contrast_group)

        # --- CCD传感器噪声 ---
        self.noise_group = DegradationGroup("CCD传感器噪声")
        self.noise_group.add_param("photon_gain", "光子增益", 0.1, 5.0, 1.0, True, 10)
        self.noise_group.add_param("read_noise_std", "读出噪声σ", 0.0, 20.0, 5.0, True, 10)
        layout.addWidget(self.noise_group)

        # --- 照明不均匀 ---
        self.vignette_group = DegradationGroup("照明不均匀(渐晕)")
        self.vignette_group.add_param("vignette_strength", "渐晕强度", 0.0, 0.5, 0.15)
        self.vignette_group.add_param("vignette_center_x", "中心X偏移", -0.5, 0.5, 0.0)
        self.vignette_group.add_param("vignette_center_y", "中心Y偏移", -0.5, 0.5, 0.0)
        layout.addWidget(self.vignette_group)

        layout.addStretch()

    # ====================================================================
    #  Tab 3: 生成控制
    # ====================================================================
    def _create_generation_tab(self):
        tab = QWidget()
        scroll = QScrollArea()
        scroll.setWidget(tab)
        scroll.setWidgetResizable(True)
        self.tabs.addTab(scroll, "生成控制")

        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        # 模式选择
        mode_group = QGroupBox("生成模式")
        mode_layout = QVBoxLayout(mode_group)
        self.manual_radio = QCheckBox("手动模式（使用当前滑块值）")
        self.manual_radio.setChecked(True)
        self.random_radio = QCheckBox("随机模式（在范围内随机采样）")
        self.manual_radio.toggled.connect(
            lambda c: self.random_radio.setChecked(not c) if c else None
        )
        self.random_radio.toggled.connect(
            lambda c: self.manual_radio.setChecked(not c) if c else None
        )
        mode_layout.addWidget(self.manual_radio)
        mode_layout.addWidget(self.random_radio)

        # 随机范围设置提示
        self.random_tip = QLabel(
            "随机模式下，几何参数和退化参数在各自滑块的\n"
            "最小值~最大值之间随机采样（偏移量范围: ±max_shift）"
        )
        self.random_tip.setStyleSheet("font-size: 11px; color: #888; padding: 4px;")
        self.random_tip.setVisible(False)
        mode_layout.addWidget(self.random_tip)
        self.random_radio.toggled.connect(self.random_tip.setVisible)

        # 随机模式额外参数
        self.random_max_shift = ParamSlider("最大偏移量", 0.1, 3.0, 2.0)
        self.random_max_shift.setVisible(False)
        mode_layout.addWidget(self.random_max_shift)
        self.random_radio.toggled.connect(self.random_max_shift.setVisible)

        layout.addWidget(mode_group)

        # 生成数量
        count_group = QGroupBox("生成设置")
        count_layout = QGridLayout(count_group)

        count_layout.addWidget(QLabel("生成数量:"), 0, 0)
        self.count_spin = QSpinBox()
        self.count_spin.setMinimum(1)
        self.count_spin.setMaximum(10000)
        self.count_spin.setValue(100)
        count_layout.addWidget(self.count_spin, 0, 1)

        count_layout.addWidget(QLabel("存储路径:"), 1, 0)
        self.path_edit = QLineEdit()
        self.path_edit.setText(os.path.join(os.path.expanduser("~"), "overlay_output"))
        count_layout.addWidget(self.path_edit, 1, 1)
        btn_browse = QPushButton("浏览")
        btn_browse.clicked.connect(self._on_browse_output)
        count_layout.addWidget(btn_browse, 1, 2)

        layout.addWidget(count_group)

        # 操作按钮
        btn_layout = QHBoxLayout()
        self.btn_generate = QPushButton("开始生成")
        self.btn_generate.setStyleSheet(
            "QPushButton { background: #217346; color: white; padding: 10px 20px; "
            "border-radius: 4px; font-weight: bold; font-size: 13px; }"
            "QPushButton:hover { background: #2D9B5E; }"
        )
        self.btn_generate.clicked.connect(self._on_generate)
        btn_layout.addWidget(self.btn_generate)

        btn_layout.addStretch()
        layout.addLayout(btn_layout)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        self.gen_status = QLabel("")
        self.gen_status.setStyleSheet("font-size: 11px; color: #666;")
        layout.addWidget(self.gen_status)

        layout.addStretch()

    # ====================================================================
    #  Tab 4: 模型测试
    # ====================================================================
    def _create_test_tab(self):
        tab = QWidget()
        scroll = QScrollArea()
        scroll.setWidget(tab)
        scroll.setWidgetResizable(True)
        self.tabs.addTab(scroll, "模型测试")

        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        # 模型加载
        model_group = QGroupBox("模型加载")
        model_layout = QGridLayout(model_group)

        model_layout.addWidget(QLabel("模型路径:"), 0, 0)
        self.model_path_edit = QLineEdit()
        model_layout.addWidget(self.model_path_edit, 0, 1)
        btn_browse_model = QPushButton("浏览")
        btn_browse_model.clicked.connect(self._on_browse_model)
        model_layout.addWidget(btn_browse_model, 0, 2)

        self.btn_load_model = QPushButton("加载模型")
        self.btn_load_model.setStyleSheet(
            "QPushButton { background: #5B2C6F; color: white; padding: 6px 16px; "
            "border-radius: 4px; font-weight: bold; }"
            "QPushButton:hover { background: #7D3C98; }"
        )
        self.btn_load_model.clicked.connect(self._on_load_model)
        model_layout.addWidget(self.btn_load_model, 1, 0, 1, 3)

        self.model_status = QLabel("模型未加载")
        self.model_status.setStyleSheet("font-size: 11px; color: #999;")
        model_layout.addWidget(self.model_status, 2, 0, 1, 3)

        layout.addWidget(model_group)

        # ---- 算法选择 ----
        algo_group = QGroupBox("算法选择")
        algo_layout = QVBoxLayout(algo_group)
        self.use_xie_method = QCheckBox("模板匹配 + Sigmoid拟合")
        self.use_xie_method.setStyleSheet(
            "QCheckBox { font-size: 12px; font-weight: bold; color: #B8860B; }"
        )
        self.use_xie_method.setToolTip(
            "勾选后，所有测试操作将使用谢子苗论文中的方法：\n"
            "1. Sobel梯度 → RMS梯度曲线\n"
            "2. Spearman模板匹配 → 像素级粗定位\n"
            "3. Sigmoid拟合 → 亚像素级精确定位\n"
            "4. 内外框中心差 → 套刻误差\n\n"
            "模板使用当前几何参数页面的图像尺寸和框尺寸，\n"
            "偏移量为0，不开启任何退化。\n\n"
            "不勾选则使用HRNet深度学习模型（需先加载模型）。"
        )
        xie_note = QLabel(
            "该方法无需加载模型，使用几何参数Tab中的尺寸生成模板"
        )
        xie_note.setStyleSheet("font-size: 10px; color: #888; padding-left: 20px;")
        algo_layout.addWidget(self.use_xie_method)
        algo_layout.addWidget(xie_note)

        # 直方图均衡化子选项
        self.use_equalize_hist = QCheckBox("启用直方图均衡化（仅建议灰度级丰富时开启）")
        self.use_equalize_hist.setStyleSheet(
            "QCheckBox { font-size: 11px; color: #666; padding-left: 20px; }"
        )
        self.use_equalize_hist.setToolTip(
            "默认关闭，使用min-max归一化保留亚像素灰度信息。\n"
            "开启后使用cv2.equalizeHist进行直方图均衡化，\n"
            "适合灰度分布丰富的真实采集图像或高强度退化仿真图像。\n"
            "对灰度级较少的理想仿真图像，开启后可能导致精度下降。"
        )
        self.use_equalize_hist.setChecked(False)
        self.use_equalize_hist.setEnabled(False)  # 仅在谢子苗方法勾选时启用
        algo_layout.addWidget(self.use_equalize_hist)

        # ---- LRSF 解码子选项（HRNet 模型专用） ----
        self.use_lrsf_check = QCheckBox("启用 LRSF 亚像素解码（仅 HRNet 模型）")
        self.use_lrsf_check.setStyleSheet(
            "QCheckBox { font-size: 11px; color: #1A5276; padding-left: 20px; }"
        )
        self.use_lrsf_check.setToolTip(
            "勾选后，HRNet 推理时使用局部对数高斯曲面拟合（LRSF）解码，\n"
            "替代默认的 Softmax 全局期望投票，可提升亚像素定位精度。\n\n"
            "前提：模型训练时需开启热力图监督（w_heatmap > 0），\n"
            "否则热力图不满足高斯假设，LRSF 结果可能比 Softmax 更差。\n\n"
            "使用模板匹配+Sigmoid拟合方法时此选项无效。"
        )
        self.use_lrsf_check.setChecked(False)
        self.use_lrsf_check.setEnabled(True)
        self.use_lrsf_check.toggled.connect(self._on_lrsf_toggled)
        algo_layout.addWidget(self.use_lrsf_check)

        layout.addWidget(algo_group)

        # 当勾选谢子苗方法时，即使没有HRNet模型也能使用测试按钮
        self.use_xie_method.toggled.connect(self._on_xie_method_toggled)

        # ---- 测试设置 ----
        setting_group = QGroupBox("测试设置")
        setting_layout = QVBoxLayout(setting_group)

        # 误差阈值行
        threshold_row = QHBoxLayout()
        threshold_row.addWidget(QLabel("误差阈值:"))
        self.error_threshold_spin = QDoubleSpinBox()
        self.error_threshold_spin.setDecimals(4)
        self.error_threshold_spin.setMinimum(0.0001)
        self.error_threshold_spin.setMaximum(10.0)
        self.error_threshold_spin.setSingleStep(0.01)
        self.error_threshold_spin.setValue(0.1)
        self.error_threshold_spin.setFixedWidth(100)
        self.error_threshold_spin.setToolTip(
            "误差绝对值超过此阈值的测试用例将被标记为超出范围。\n"
            "用于计算通过率和高亮显示。默认 0.1 像素。"
        )
        threshold_row.addWidget(self.error_threshold_spin)
        threshold_row.addWidget(QLabel("像素"))
        threshold_row.addStretch()
        setting_layout.addLayout(threshold_row)

        # 可视化输出行
        viz_row = QHBoxLayout()
        self.enable_viz_check = QCheckBox("输出可视化结果")
        self.enable_viz_check.setToolTip(
            "勾选后，每次测试会在指定目录下生成可视化文件：\n"
            "热力图、NAAM特征图对比、通道权重、角点叠加图等\n"
            "（仅对HRNet模型有效，谢子苗方法忽略此选项）"
        )
        viz_row.addWidget(self.enable_viz_check)
        self.viz_path_edit = QLineEdit()
        self.viz_path_edit.setPlaceholderText("选择输出目录...")
        self.viz_path_edit.setMinimumWidth(200)
        viz_row.addWidget(self.viz_path_edit, 1)
        btn_viz_browse = QPushButton("浏览")
        btn_viz_browse.setFixedWidth(60)
        btn_viz_browse.clicked.connect(self._on_browse_viz_path)
        viz_row.addWidget(btn_viz_browse)
        setting_layout.addLayout(viz_row)

        layout.addWidget(setting_group)

        # 测试操作
        test_group = QGroupBox("测试操作")
        test_layout = QVBoxLayout(test_group)

        btn_row = QHBoxLayout()
        self.btn_test_single = QPushButton("测试当前图像")
        self.btn_test_single.clicked.connect(self._on_test_single)
        self.btn_test_single.setEnabled(False)
        btn_row.addWidget(self.btn_test_single)

        self.btn_test_batch = QPushButton("批量测试")
        self.btn_test_batch.clicked.connect(self._on_test_batch)
        self.btn_test_batch.setEnabled(False)
        btn_row.addWidget(self.btn_test_batch)

        self.btn_export_log = QPushButton("导出结果")
        self.btn_export_log.clicked.connect(self._on_export_log)
        self.btn_export_log.setEnabled(False)
        btn_row.addWidget(self.btn_export_log)

        test_layout.addLayout(btn_row)

        # --- 导入参数表测试（第二行按钮） ---
        btn_row2 = QHBoxLayout()
        self.btn_test_csv = QPushButton("导入参数表测试")
        self.btn_test_csv.setStyleSheet(
            "QPushButton { background: #1A6B3C; color: white; padding: 6px 16px; "
            "border-radius: 4px; font-weight: bold; }"
            "QPushButton:hover { background: #228B4A; }"
            "QPushButton:disabled { background: #aaa; }"
        )
        self.btn_test_csv.clicked.connect(self._on_test_csv)
        self.btn_test_csv.setEnabled(False)
        btn_row2.addWidget(self.btn_test_csv)

        # 勾选框：是否保存测试图片
        self.save_test_images_check = QCheckBox("生成测试图片")
        self.save_test_images_check.setToolTip(
            "勾选后，导入参数表测试时会将每个测试用例的图片\n"
            "保存到 test_images/ 目录下（按执行时间分子文件夹）。\n"
            "图片以偏移量和退化参数命名。"
        )
        self.save_test_images_check.setStyleSheet(
            "QCheckBox { font-size: 11px; color: #555; }"
        )
        btn_row2.addWidget(self.save_test_images_check)

        btn_row2.addStretch()
        test_layout.addLayout(btn_row2)

        csv_tip = QLabel("从CSV参数表导入，内存中生成图像并直接推理")
        csv_tip.setStyleSheet("font-size: 10px; color: #888; padding-left: 4px;")
        test_layout.addWidget(csv_tip)

        self.test_progress = QProgressBar()
        self.test_progress.setVisible(False)
        test_layout.addWidget(self.test_progress)

        self.test_status = QLabel("")
        self.test_status.setStyleSheet("font-size: 11px; color: #666;")
        test_layout.addWidget(self.test_status)

        layout.addWidget(test_group)

        layout.addStretch()

    # ====================================================================
    #  从UI收集所有参数
    # ====================================================================
    def _collect_config(self):
        """从所有Tab的控件中收集当前参数值，组装为config字典"""
        config = {}

        # 几何参数
        for key, widget in self.geo_params.items():
            config[key] = widget.value()

        # 基础光学PSF（几何参数Tab中的一部分）
        config['enable_base_psf'] = self.base_psf_group.isChecked()
        config['base_psf_sigma'] = self.base_psf_sigma.value()

        # 非对称光学模糊
        config['enable_asymmetric_blur'] = self.blur_group.isChecked()
        for key, widget in self.blur_group.param_widgets.items():
            config[key] = widget.value()
        config['blur_spatial_variation'] = self.blur_group.get_spatial_enabled()
        config['blur_gradient_direction'] = self.blur_dir_combo.currentText()

        # 层间离焦
        config['enable_layer_defocus'] = self.defocus_group.isChecked()
        for key, widget in self.defocus_group.param_widgets.items():
            config[key] = widget.value()
        config['defocus_spatial_variation'] = self.defocus_group.get_spatial_enabled()

        # 层间对比度
        config['enable_layer_contrast'] = self.contrast_group.isChecked()
        for key, widget in self.contrast_group.param_widgets.items():
            config[key] = widget.value()

        # CCD噪声
        config['enable_sensor_noise'] = self.noise_group.isChecked()
        for key, widget in self.noise_group.param_widgets.items():
            config[key] = widget.value()

        # 照明不均匀
        config['enable_vignetting'] = self.vignette_group.isChecked()
        for key, widget in self.vignette_group.param_widgets.items():
            config[key] = widget.value()

        return config

    def _collect_random_ranges(self):
        """收集随机模式的参数范围"""
        max_shift = self.random_max_shift.value()
        config = self._collect_config()

        ranges = {
            # 几何参数（随机范围）
            'image_size': config['image_size'],  # 固定
            'outer_half': config['outer_half'],  # 固定
            'inner_half': config['inner_half'],  # 固定
            'shift_x': (-max_shift, max_shift),
            'shift_y': (-max_shift, max_shift),
            'rotation_deg': (-3.0, 3.0),
            'supersample': config['supersample'],  # 固定
        }

        # 退化参数：启用的退化在合理范围内随机
        ranges['enable_layer_contrast'] = config['enable_layer_contrast']
        if config['enable_layer_contrast']:
            ranges['bg_gray'] = (160, 230)
            ranges['outer_contrast'] = (60, 140)
            ranges['inner_contrast'] = (20, 80)

        ranges['enable_layer_defocus'] = config['enable_layer_defocus']
        if config['enable_layer_defocus']:
            ranges['outer_defocus_sigma'] = (0.0, 1.5)
            ranges['inner_defocus_sigma'] = (0.5, 3.0)
            ranges['defocus_spatial_variation'] = config['defocus_spatial_variation']
            ranges['defocus_gradient_strength'] = (0.0, 1.0)

        ranges['enable_asymmetric_blur'] = config['enable_asymmetric_blur']
        if config['enable_asymmetric_blur']:
            ranges['blur_sigma_x'] = (0.3, 2.0)
            ranges['blur_sigma_y'] = (0.3, 2.0)
            ranges['blur_theta'] = (0.0, 180.0)
            ranges['blur_spatial_variation'] = config['blur_spatial_variation']
            ranges['blur_gradient_direction'] = config['blur_gradient_direction']
            ranges['blur_gradient_strength'] = (0.0, 1.5)

        ranges['enable_vignetting'] = config['enable_vignetting']
        if config['enable_vignetting']:
            ranges['vignette_strength'] = (0.05, 0.3)
            ranges['vignette_center_x'] = (-0.2, 0.2)
            ranges['vignette_center_y'] = (-0.2, 0.2)

        ranges['enable_sensor_noise'] = config['enable_sensor_noise']
        if config['enable_sensor_noise']:
            ranges['photon_gain'] = (0.3, 3.0)
            ranges['read_noise_std'] = (1.0, 15.0)

        return ranges

    # ====================================================================
    #  事件处理
    # ====================================================================
    def _on_preview(self):
        """预览按钮：用当前参数生成一张图像并显示"""
        try:
            config = self._collect_config()
            image, outer_c, inner_c, _ = self.generator.generate_single(config)
            self._show_preview(image, config, outer_c, inner_c)
            # 保存当前预览数据（供测试使用）
            self._preview_data = (image, outer_c, inner_c, config)
        except Exception as e:
            from engine.error_logger import log_exception, get_session_log_path
            log_exception(e, context="_on_preview 生成预览图像")
            QMessageBox.critical(
                self, "预览出错",
                f"生成预览时发生错误:\n{e}\n\n错误已记录到日志:\n{get_session_log_path()}"
            )

    def _show_preview(self, image, config, outer_c=None, inner_c=None):
        """在预览区域显示图像"""
        try:
            # 转为RGB
            display = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

            # ----- 绘制角点标记 -----
            # 注意：传入的outer_c和inner_c坐标已经包含了旋转变换，
            # 所以这里直接使用即可在旋转后的角点上标记
            if outer_c:
                for x, y in outer_c:
                    cx, cy = int(round(float(x))), int(round(float(y)))
                    # 外框用红色十字 + 小圆圈双重标记，提升可见性
                    cv2.drawMarker(display, (cx, cy), (255, 40, 40),
                                   cv2.MARKER_CROSS, 8, 1)
                    cv2.circle(display, (cx, cy), 2, (255, 40, 40), 1)
            if inner_c:
                for x, y in inner_c:
                    cx, cy = int(round(float(x))), int(round(float(y)))
                    # 内框用蓝色十字 + 小圆圈
                    cv2.drawMarker(display, (cx, cy), (40, 120, 255),
                                   cv2.MARKER_CROSS, 8, 1)
                    cv2.circle(display, (cx, cy), 2, (40, 120, 255), 1)

            # ----- 关键修复：用整数倍 INTER_NEAREST 放大 -----
            # 之前的版本用了非整数倍缩放（如3.046倍），会导致同一条直线
            # 上不同位置的像素被复制的次数不一致（有的3次、有的4次），
            # 视觉上看起来像是"阶梯状模糊"。
            #
            # 改为使用整数倍放大后，每个源像素被均匀复制为 N×N 的方块，
            # 保证了放大后像素网格的严格周期性，斜边看起来清晰锐利。
            preview_w = self.preview_label.width()
            preview_h = self.preview_label.height()
            src_h, src_w = display.shape[:2]

            # 计算能完整适配label的最大整数倍率（至少1倍）
            scale_int = max(1, min(preview_w // src_w, preview_h // src_h))

            # 用INTER_NEAREST做整数倍放大，保持像素完全锐利
            display_scaled = cv2.resize(
                display, None, fx=scale_int, fy=scale_int,
                interpolation=cv2.INTER_NEAREST
            )

            # ----- 转为QImage，注意保证数据连续性 -----
            # np.ascontiguousarray确保内存布局连续，避免Qt渲染问题
            display_scaled = np.ascontiguousarray(display_scaled)
            h, w, c = display_scaled.shape
            qimg = QImage(display_scaled.data, w, h, w * c,
                          QImage.Format.Format_RGB888)
            # 复制一份，避免numpy数组被回收后Qt读到已释放内存
            qimg = qimg.copy()

            pixmap = QPixmap.fromImage(qimg)

            # ----- 关键修复：禁止Qt的自动DPI缩放 -----
            # 在高DPI屏幕上，Qt默认会对pixmap做devicePixelRatio缩放，
            # 这个缩放用的是平滑插值，会把我们精心保持的锐利像素变模糊。
            # 把devicePixelRatio设为1可以绕过这个自动缩放。
            pixmap.setDevicePixelRatio(1.0)

            # 设置pixmap时确保label不再做二次缩放（scaledContents=False）
            self.preview_label.setScaledContents(False)
            self.preview_label.setPixmap(pixmap)

            # ----- 生成丰富的预览信息文本 -----
            self.preview_info.setText(self._build_preview_info_text(config))
        except Exception as e:
            try:
                from engine.error_logger import log_exception
                log_exception(e, context="_show_preview 预览图像绘制")
            except Exception:
                pass
            self.preview_info.setText(f"预览绘制出错: {e}")

    def _build_preview_info_text(self, config):
        """
        根据config构建多行预览信息文本。
        包括几何参数 + 所有启用的物理退化参数。
        """
        lines = []

        # ----- 第一行：基础几何信息 -----
        sz = config.get('image_size', '?')
        sx = config.get('shift_x', 0)
        sy = config.get('shift_y', 0)
        rot = config.get('rotation_deg', 0)
        lines.append(
            f"尺寸: {sz}×{sz}  |  偏移: ({sx:+.3f}, {sy:+.3f})  |  旋转: {rot:+.2f}°"
        )

        # 基础光学PSF状态
        if config.get('enable_base_psf', True):
            psf_s = config.get('base_psf_sigma', 0.6)
            lines.append(f"基础光学PSF: σ={psf_s:.2f}  |  超采样: {config.get('supersample', 30)}×")
        else:
            lines.append(f"⚠ 基础PSF已关闭  |  超采样: {config.get('supersample', 30)}×")

        # ----- 第二行起：已启用的物理退化 -----
        active_degradations = []

        # 层间对比度
        if config.get('enable_layer_contrast', False):
            bg = config.get('bg_gray', 200)
            oc = config.get('outer_contrast', 100)
            ic = config.get('inner_contrast', 40)
            active_degradations.append(
                f"[对比度] bg={bg}, 外框Δ={oc}, 内框Δ={ic}"
            )

        # 层间离焦
        if config.get('enable_layer_defocus', False):
            os = config.get('outer_defocus_sigma', 0.3)
            is_ = config.get('inner_defocus_sigma', 1.5)
            spatial = config.get('defocus_spatial_variation', False)
            text = f"[离焦] 外σ={os:.2f}, 内σ={is_:.2f}"
            if spatial:
                gs = config.get('defocus_gradient_strength', 0)
                text += f", 非均匀(强度={gs:.2f})"
            active_degradations.append(text)

        # 非对称光学模糊
        if config.get('enable_asymmetric_blur', False):
            bsx = config.get('blur_sigma_x', 0.8)
            bsy = config.get('blur_sigma_y', 1.5)
            bth = config.get('blur_theta', 0)
            spatial = config.get('blur_spatial_variation', False)
            text = f"[非对称模糊] σx={bsx:.2f}, σy={bsy:.2f}, θ={bth:.0f}°"
            if spatial:
                bdir = config.get('blur_gradient_direction', 'X')
                bgs = config.get('blur_gradient_strength', 0)
                text += f", 非均匀({bdir}向, 强度={bgs:.2f})"
            active_degradations.append(text)

        # CCD噪声
        if config.get('enable_sensor_noise', False):
            gain = config.get('photon_gain', 1.0)
            read = config.get('read_noise_std', 5.0)
            active_degradations.append(
                f"[CCD噪声] 光子增益={gain:.2f}, 读出σ={read:.2f}"
            )

        # 渐晕
        if config.get('enable_vignetting', False):
            vs = config.get('vignette_strength', 0.15)
            vcx = config.get('vignette_center_x', 0)
            vcy = config.get('vignette_center_y', 0)
            active_degradations.append(
                f"[渐晕] 强度={vs:.2f}, 中心偏移=({vcx:+.2f}, {vcy:+.2f})"
            )

        if active_degradations:
            lines.append("启用的退化因素:")
            lines.extend("  • " + s for s in active_degradations)
        else:
            lines.append("无启用的物理退化（理想图像）")

        return "\n".join(lines)

    def _on_browse_output(self):
        path = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if path:
            self.path_edit.setText(path)

    def _on_generate(self):
        """开始批量生成"""
        output_dir = self.path_edit.text().strip()
        if not output_dir:
            QMessageBox.warning(self, "提示", "请设置存储路径")
            return

        count = self.count_spin.value()
        is_random = self.random_radio.isChecked()

        if is_random:
            random_ranges = self._collect_random_ranges()
            config = None
        else:
            config = self._collect_config()
            random_ranges = None
            count = 1  # 手动模式固定生成1张

        self.progress_bar.setVisible(True)
        self.progress_bar.setMaximum(count)
        self.progress_bar.setValue(0)
        self.btn_generate.setEnabled(False)
        self.gen_status.setText("正在生成...")

        self.gen_thread = GenerationThread(
            self.generator, output_dir, count, config, random_ranges
        )
        self.gen_thread.progress.connect(self._on_gen_progress)
        self.gen_thread.finished.connect(self._on_gen_finished)
        self.gen_thread.error.connect(self._on_gen_error)
        self.gen_thread.start()

    def _on_gen_progress(self, current, total, image):
        self.progress_bar.setValue(current)
        self.gen_status.setText(f"正在生成: {current}/{total}")
        # 实时预览最新生成的图像
        if image is not None and current % max(1, total // 10) == 0:
            config = self._collect_config()
            self._show_preview(image, config)

    def _on_gen_finished(self, metadata):
        self.progress_bar.setVisible(False)
        self.btn_generate.setEnabled(True)

        info = metadata.get("generation_info", {})
        count = info.get("total_count", 0)
        elapsed = info.get("elapsed_seconds", 0)
        output_dir = info.get("output_dir", "")
        folder_name = info.get("folder_name", "")
        csv_path = info.get("csv_path", "")

        self.gen_status.setText(f"生成完成: {count}张, 耗时{elapsed:.1f}秒")

        # 弹窗通知
        msg = (f"生成完成！\n\n"
               f"数量: {count} 张\n"
               f"耗时: {elapsed:.1f} 秒\n"
               f"文件夹: {folder_name}\n"
               f"路径: {output_dir}\n"
               f"参数清单: params.csv")
        QMessageBox.information(self, "生成完成", msg)

        # 显示最后一张图像（v2中图片直接在output_dir下，无images子目录）
        samples = metadata.get("samples", [])
        if samples:
            last = samples[-1]
            img_path = os.path.join(output_dir, last["filename"])
            if os.path.exists(img_path):
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    config = self._collect_config()
                    outer_c = [tuple(c) for c in last.get("outer_corners", [])]
                    inner_c = [tuple(c) for c in last.get("inner_corners", [])]
                    self._show_preview(img, config, outer_c, inner_c)

    def _on_gen_error(self, msg):
        self.progress_bar.setVisible(False)
        self.btn_generate.setEnabled(True)
        self.gen_status.setText(f"生成出错: {msg}")
        try:
            from engine.error_logger import log_message, get_session_log_path
            log_message(f"批量生成失败: {msg}", level="ERROR")
            log_path = get_session_log_path()
        except Exception:
            log_path = "error_logs/"
        QMessageBox.critical(
            self, "错误",
            f"生成失败:\n{msg}\n\n错误已记录到日志:\n{log_path}"
        )

    # ---- 模型测试 ----
    def _on_browse_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择模型文件", "", "PyTorch模型 (*.pth);;所有文件 (*)"
        )
        if path:
            self.model_path_edit.setText(path)

    def _on_load_model(self):
        path = self.model_path_edit.text().strip()
        if not path:
            QMessageBox.warning(self, "提示", "请选择模型文件")
            return

        if not self.tester.is_torch_available():
            QMessageBox.warning(self, "错误", "PyTorch未安装，无法加载模型")
            return

        self.model_status.setText("正在加载...")
        QApplication.processEvents()

        try:
            success, msg = self.tester.load_model(path)
            self.model_status.setText(msg)

            if success:
                self.btn_test_single.setEnabled(True)
                self.btn_test_batch.setEnabled(True)
                self.btn_test_csv.setEnabled(True)
                self.model_status.setStyleSheet("font-size: 11px; color: #217346;")
                # 加载成功时记录INFO日志
                try:
                    from engine.error_logger import log_message
                    log_message(f"模型加载成功: {path}", level="INFO")
                except Exception:
                    pass
            else:
                self.model_status.setStyleSheet("font-size: 11px; color: #C00000;")
                # 加载失败时记录ERROR日志
                try:
                    from engine.error_logger import log_message
                    log_message(f"模型加载失败: {path} | 原因: {msg}", level="ERROR")
                except Exception:
                    pass
        except Exception as e:
            from engine.error_logger import log_exception, get_session_log_path
            log_exception(e, context=f"_on_load_model 加载模型 {path}")
            self.model_status.setText(f"加载异常: {e}")
            self.model_status.setStyleSheet("font-size: 11px; color: #C00000;")
            QMessageBox.critical(
                self, "加载失败",
                f"模型加载过程抛出异常:\n{e}\n\n错误已记录到日志:\n{get_session_log_path()}"
            )

    def _on_xie_method_toggled(self, checked):
        """谢子苗方法勾选状态变化时，更新按钮和子选项可用性"""
        # 直方图均衡化子选项仅在谢子苗方法勾选时可用
        self.use_equalize_hist.setEnabled(checked)
        if not checked:
            self.use_equalize_hist.setChecked(False)

        # LRSF 子选项仅在 HRNet 模式（未勾选谢子苗方法）时可用
        self.use_lrsf_check.setEnabled(not checked)
        if checked:
            self.use_lrsf_check.setChecked(False)

        if checked:
            # 谢子苗方法不需要HRNet模型，按钮直接可用
            self.btn_test_single.setEnabled(True)
            self.btn_test_batch.setEnabled(True)
            self.btn_test_csv.setEnabled(True)
        else:
            # 取消勾选后，恢复为需要HRNet模型才能用
            has_model = self.tester.model is not None
            self.btn_test_single.setEnabled(has_model)
            self.btn_test_batch.setEnabled(has_model)
            self.btn_test_csv.setEnabled(has_model)

    def _on_lrsf_toggled(self, checked):
        """LRSF 开关变化时同步更新 tester 的解码模式"""
        self.tester.use_lrsf = checked

    def _on_test_single(self):
        """测试当前预览的图像"""
        if not hasattr(self, '_preview_data') or self._preview_data is None:
            QMessageBox.warning(self, "提示", "请先点击「预览」生成图像")
            return

        try:
            image, outer_c, inner_c, config = self._preview_data
            true_dx = config.get('shift_x', 0)
            true_dy = config.get('shift_y', 0)

            if self.use_xie_method.isChecked():
                # ---- 使用谢子苗方法 ----
                from engine.xie_sigmoid_method import test_single_xie
                img_sz = self.geo_params['image_size'].value()
                o_half = self.geo_params['outer_half'].value()
                i_half = self.geo_params['inner_half'].value()
                result = test_single_xie(
                    image, true_dx, true_dy, img_sz, o_half, i_half,
                    use_equalize_hist=self.use_equalize_hist.isChecked()
                )
            else:
                # ---- 使用HRNet模型 ----
                if self.tester.model is None:
                    QMessageBox.warning(self, "提示", "请先加载模型")
                    return
                # 设置可视化输出属性
                viz_path = self.viz_path_edit.text().strip()
                if self.enable_viz_check.isChecked() and viz_path:
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    _viz_session_dir = os.path.join(viz_path, timestamp)
                    self.tester.enable_viz_output = True
                    self.tester.viz_output_dir = _viz_session_dir
                else:
                    _viz_session_dir = None
                    self.tester.enable_viz_output = False
                    self.tester.viz_output_dir = None

                result = self.tester.test_single(
                    image, outer_c, inner_c, true_dx, true_dy
                )

                # 单张测试可视化文件保存
                if _viz_session_dir and 'viz_data' in result:
                    _case_dir = os.path.join(_viz_session_dir, "0001_current_preview")
                    try:
                        self.tester.save_viz_output(result, _case_dir)
                    except Exception:
                        pass
                    result.pop('viz_data', None)

            if "error" in result and isinstance(result["error"], str):
                # 模型返回的错误（非异常），也记录到日志
                try:
                    from engine.error_logger import log_message
                    log_message(f"单张测试返回错误: {result['error']}", level="WARN")
                except Exception:
                    pass
                QMessageBox.warning(self, "错误", result["error"])
                return

            # 显示到表格
            self.result_table.setRowCount(1)
            row_data = [
                "当前预览",
                f"{result.get('true_dx', 0):.4f}",
                f"{result.get('true_dy', 0):.4f}",
                f"{result.get('pred_dx', 0):.4f}",
                f"{result.get('pred_dy', 0):.4f}",
                f"{result.get('error_dx', 0):.4f}",
                f"{result.get('error_dy', 0):.4f}",
            ]
            for col, val in enumerate(row_data):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.result_table.setItem(0, col, item)

            self.summary_label.setText(
                f"单张测试 | 误差: dx={result.get('error_dx', 0):.6f}, "
                f"dy={result.get('error_dy', 0):.6f}"
            )
            self.test_status.setText("单张测试完成")

            self.last_test_results = [result]
            self.last_test_summary = {"total": 1}
            self.btn_export_log.setEnabled(True)

            # 预览区更新为拼接图（步骤4）
            if 'image' in result:
                preview_img = self._build_test_preview_image(result)
                if preview_img is not None:
                    self._display_preview_array(preview_img)
                self.preview_info.setText(self._build_test_info_text(result))
        except Exception as e:
            from engine.error_logger import log_exception, get_session_log_path
            log_exception(e, context="_on_test_single 单张推理测试")
            self.test_status.setText(f"测试出错: {e}")
            QMessageBox.critical(
                self, "测试失败",
                f"单张测试抛出异常:\n{e}\n\n错误已记录到日志:\n{get_session_log_path()}"
            )

    def _on_test_batch(self):
        """批量测试"""
        data_dir = QFileDialog.getExistingDirectory(
            self, "选择包含metadata.json的数据目录"
        )
        if not data_dir:
            return

        self.test_progress.setVisible(True)
        self.test_progress.setValue(0)
        self.btn_test_batch.setEnabled(False)
        self.test_status.setText("正在批量测试...")

        # 设置可视化输出属性（仅HRNet模式）
        viz_path = self.viz_path_edit.text().strip()
        if self.enable_viz_check.isChecked() and viz_path \
                and not self.use_xie_method.isChecked():
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            self.tester.enable_viz_output = True
            self.tester.viz_output_dir = os.path.join(viz_path, timestamp)
        else:
            self.tester.enable_viz_output = False
            self.tester.viz_output_dir = None

        if self.use_xie_method.isChecked():
            # ---- 谢子苗方法 ----
            img_sz = self.geo_params['image_size'].value()
            o_half = self.geo_params['outer_half'].value()
            i_half = self.geo_params['inner_half'].value()
            self.xie_thread = XieBatchThread(
                data_dir, img_sz, o_half, i_half,
                use_equalize_hist=self.use_equalize_hist.isChecked()
            )
            self.xie_thread.progress.connect(self._on_test_progress)
            self.xie_thread.finished.connect(self._on_test_finished)
            self.xie_thread.error.connect(self._on_test_error)
            self.xie_thread.start()
        else:
            # ---- HRNet模型 ----
            self.test_thread = TestThread(self.tester, data_dir)
            self.test_thread.progress.connect(self._on_test_progress)
            self.test_thread.finished.connect(self._on_test_finished)
            self.test_thread.error.connect(self._on_test_error)
            self.test_thread.start()

    def _on_test_progress(self, current, total):
        self.test_progress.setMaximum(total)
        self.test_progress.setValue(current)
        self.test_status.setText(f"测试中: {current}/{total}")

    def _on_test_finished(self, results, summary):
        # 线程已完成，安全释放（deleteLater 推迟到下一次事件循环，避免析构时死锁）
        if self.test_thread is not None:
            self.test_thread.deleteLater()
            self.test_thread = None

        self.test_progress.setVisible(False)
        self.btn_test_batch.setEnabled(True)

        threshold = self.error_threshold_spin.value()

        # 填充结果表格
        # 先重置为0行再设置目标行数：确保旧 QTableWidgetItem 被 Qt 统一析构，
        # 避免第二次测试时逐格替换引发大量析构+重绘导致主线程卡死
        self.result_table.setUpdatesEnabled(False)
        self.result_table.setRowCount(0)
        self.result_table.setRowCount(len(results))
        exceed_count = 0
        valid_count = 0
        for row, r in enumerate(results):
            if "error" in r and isinstance(r.get("error"), str):
                row_data = [r.get("filename", "?"), "错误", r["error"], "", "", "", ""]
            else:
                row_data = [
                    r.get("filename", "?"),
                    f"{r.get('true_dx', 0):.4f}",
                    f"{r.get('true_dy', 0):.4f}",
                    f"{r.get('pred_dx', 0):.4f}",
                    f"{r.get('pred_dy', 0):.4f}",
                    f"{r.get('error_dx', 0):.4f}",
                    f"{r.get('error_dy', 0):.4f}",
                ]
                valid_count += 1
                # 检查是否超出阈值
                abs_ex = abs(r.get('error_dx', 0))
                abs_ey = abs(r.get('error_dy', 0))
                if abs_ex > threshold or abs_ey > threshold:
                    exceed_count += 1
            for col, val in enumerate(row_data):
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                # 高亮大误差（使用可配置阈值）
                if col >= 5 and val not in ("", "错误"):
                    try:
                        if abs(float(val)) > threshold:
                            item.setBackground(QColor(255, 230, 230))
                    except ValueError:
                        pass
                self.result_table.setItem(row, col, item)

        # 汇总
        if "error" in summary:
            self.summary_label.setText(f"错误: {summary['error']}")
        else:
            self.summary_label.setText(
                f"测试完成 | MAE_X: {summary.get('MAE_X', 0):.6f} | "
                f"MAE_Y: {summary.get('MAE_Y', 0):.6f} | "
                f"RMSE_X: {summary.get('RMSE_X', 0):.6f} | "
                f"RMSE_Y: {summary.get('RMSE_Y', 0):.6f}"
            )
        self.test_status.setText(f"批量测试完成, 共{summary.get('total', 0)}张")

        # 显示统计信息
        pass_count = valid_count - exceed_count
        pass_rate = (pass_count / valid_count * 100) if valid_count > 0 else 0
        self.stats_label.setText(
            f"总测试数据: {len(results)} 条  |  "
            f"成功: {valid_count} 条  |  "
            f"超出阈值(>{threshold:.4f}): {exceed_count} 条  |  "
            f"通过率: {pass_rate:.2f}%"
        )
        self.stats_label.setVisible(True)
        self.result_table.setUpdatesEnabled(True)

        self.last_test_results = results
        self.last_test_summary = summary
        self.btn_export_log.setEnabled(True)

        # 自动选中第一行，触发预览联动（步骤5）
        if results:
            self.result_table.setCurrentCell(0, 0)

    def _on_test_error(self, msg):
        if self.test_thread is not None:
            self.test_thread.deleteLater()
            self.test_thread = None
        self.test_progress.setVisible(False)
        self.btn_test_batch.setEnabled(True)
        self.test_status.setText(f"测试出错: {msg}")
        try:
            from engine.error_logger import log_message, get_session_log_path
            log_message(f"批量测试线程报错: {msg}", level="ERROR")
            log_path = get_session_log_path()
        except Exception:
            log_path = "error_logs/"
        QMessageBox.critical(
            self, "错误",
            f"测试失败:\n{msg}\n\n错误已记录到日志:\n{log_path}"
        )

    def _on_export_log(self):
        """导出测试结果为CSV"""
        if not self.last_test_results:
            QMessageBox.warning(self, "提示", "没有可导出的测试结果")
            return

        # 使用文件对话框直接选择CSV文件保存路径
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        default_name = f"test_result_{timestamp}.csv"
        save_path, _ = QFileDialog.getSaveFileName(
            self, "导出测试结果CSV", default_name,
            "CSV文件 (*.csv);;所有文件 (*)"
        )
        if not save_path:
            return

        try:
            threshold = self.error_threshold_spin.value()
            from engine.model_tester import ModelTester
            ModelTester.save_test_csv(
                self.last_test_results,
                self.last_test_summary or {},
                save_path,
                threshold=threshold
            )
            QMessageBox.information(self, "导出成功",
                                    f"测试结果已保存到:\n{save_path}")
        except Exception as e:
            from engine.error_logger import log_exception, get_session_log_path
            log_exception(e, context=f"_on_export_log 导出到 {save_path}")
            QMessageBox.critical(
                self, "导出失败",
                f"结果导出失败:\n{e}\n\n错误已记录到:\n{get_session_log_path()}"
            )

    # ====================================================================
    #  CSV参数表导入测试
    # ====================================================================

    def _on_test_csv(self):
        """导入CSV参数表并启动测试"""
        # ---- 前置检查：非谢子苗方法需要模型已加载 ----
        if not self.use_xie_method.isChecked() and self.tester.model is None:
            QMessageBox.warning(self, "提示", "请先加载模型，再导入参数表测试")
            return

        # ---- 选择CSV文件 ----
        csv_path, _ = QFileDialog.getOpenFileName(
            self, "选择参数表CSV文件", "",
            "CSV文件 (*.csv);;所有文件 (*)"
        )
        if not csv_path:
            return

        # ---- 格式校验 ----
        from engine.overlay_generator import OverlayImageGenerator
        is_valid, msg, row_count = OverlayImageGenerator.validate_csv_format(csv_path)

        if not is_valid:
            # 格式有误，记录日志并提示
            try:
                from engine.error_logger import log_message
                log_message(
                    f"CSV格式校验失败 [{csv_path}]: {msg}", level="ERROR"
                )
            except Exception:
                pass
            QMessageBox.critical(
                self, "CSV格式错误",
                f"导入的参数表格式有误，无法继续测试。\n\n{msg}"
            )
            return

        # ---- 确定是否保存图片 ----
        save_images_dir = None
        save_images = self.save_test_images_check.isChecked()
        if save_images:
            base_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "test_images"
            )
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            save_images_dir = os.path.join(base_dir, timestamp)

        # ---- 参数范围检查（仅HRNet模式）----
        range_warn_text = ""
        if not self.use_xie_method.isChecked():
            try:
                import csv as _csv
                from engine.model_tester import ModelTester as _MT
                with open(csv_path, 'r', encoding='utf-8') as _f:
                    _rows = list(_csv.DictReader(_f))
                # 汇总各参数的超范围最大值和涉及行数
                _exceed = {}  # key -> (max_seen, count)
                for _row in _rows:
                    try:
                        _cfg = _MT._csv_row_to_config(_row)
                        for _w in _MT.check_param_ranges(_cfg):
                            _param = _w.split('=')[0]
                            _val = float(_w.split('=')[1].split(' ')[0])
                            if _param not in _exceed:
                                _exceed[_param] = (_val, 1)
                            else:
                                _exceed[_param] = (
                                    max(_exceed[_param][0], _val),
                                    _exceed[_param][1] + 1
                                )
                    except Exception:
                        pass
                if _exceed:
                    _lines = []
                    for _param, (_max_v, _cnt) in _exceed.items():
                        _lines.append(f"  - {_param}: 最大={_max_v:.2f}, 涉及{_cnt}条")
                    range_warn_text = (
                        "\n\n⚠ 以下参数在部分用例中超出训练集范围：\n"
                        + "\n".join(_lines)
                        + "\n超出范围的用例可能产生不可靠的预测结果。"
                    )
            except Exception:
                pass

        # ---- 确认开始 ----
        save_note = ""
        if save_images:
            save_note = f"\n图片将保存到: {save_images_dir}\n"
        reply = QMessageBox.question(
            self, "确认导入测试",
            f"参数表校验通过，共{row_count}条数据。\n\n"
            f"将在内存中逐条生成图像并推理。\n"
            f"{save_note}"
            f"{range_warn_text}\n"
            f"是否开始测试？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        # ---- 设置可视化输出属性（仅HRNet模式）----
        viz_path = self.viz_path_edit.text().strip()
        if self.enable_viz_check.isChecked() and viz_path \
                and not self.use_xie_method.isChecked():
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            self.tester.enable_viz_output = True
            self.tester.viz_output_dir = os.path.join(viz_path, timestamp)
        else:
            self.tester.enable_viz_output = False
            self.tester.viz_output_dir = None

        # ---- 启动后台线程 ----
        self.test_progress.setVisible(True)
        self.test_progress.setValue(0)
        self.btn_test_csv.setEnabled(False)
        self.btn_test_batch.setEnabled(False)
        self.test_status.setText(f"正在从参数表测试 (共{row_count}条)...")

        if self.use_xie_method.isChecked():
            # ---- 谢子苗方法 ----
            img_sz = self.geo_params['image_size'].value()
            o_half = self.geo_params['outer_half'].value()
            i_half = self.geo_params['inner_half'].value()
            self.xie_thread = XieCsvTestThread(
                csv_path, img_sz, o_half, i_half,
                use_equalize_hist=self.use_equalize_hist.isChecked(),
                save_images_dir=save_images_dir
            )
            self.xie_thread.progress.connect(self._on_csv_test_progress)
            self.xie_thread.finished.connect(self._on_csv_test_finished)
            self.xie_thread.error.connect(self._on_csv_test_error)
            self.xie_thread.start()
        else:
            # ---- HRNet模型 ----
            self.csv_test_thread = CsvTestThread(
                self.tester, csv_path,
                save_images_dir=save_images_dir
            )
            self.csv_test_thread.progress.connect(self._on_csv_test_progress)
            self.csv_test_thread.finished.connect(self._on_csv_test_finished)
            self.csv_test_thread.error.connect(self._on_csv_test_error)
            self.csv_test_thread.start()

    def _on_csv_test_progress(self, current, total):
        self.test_progress.setMaximum(total)
        self.test_progress.setValue(current)
        self.test_status.setText(f"参数表测试中: {current}/{total}")

    def _on_csv_test_finished(self, results, summary):
        # 线程已完成，安全释放
        if self.csv_test_thread is not None:
            self.csv_test_thread.deleteLater()
            self.csv_test_thread = None

        self.test_progress.setVisible(False)
        self.btn_test_csv.setEnabled(True)
        self.btn_test_batch.setEnabled(True)

        threshold = self.error_threshold_spin.value()

        # 填充结果表格（复用已有的表格UI）
        self.result_table.setUpdatesEnabled(False)
        self.result_table.setRowCount(0)
        self.result_table.setRowCount(len(results))
        exceed_count = 0
        valid_count = 0
        for row, r in enumerate(results):
            if "error" in r and isinstance(r.get("error"), str):
                row_data = [r.get("filename", "?"), "错误", r["error"],
                            "", "", "", ""]
            else:
                row_data = [
                    r.get("filename", "?"),
                    f"{r.get('true_dx', 0):.4f}",
                    f"{r.get('true_dy', 0):.4f}",
                    f"{r.get('pred_dx', 0):.4f}",
                    f"{r.get('pred_dy', 0):.4f}",
                    f"{r.get('error_dx', 0):.4f}",
                    f"{r.get('error_dy', 0):.4f}",
                ]
                valid_count += 1
                abs_ex = abs(r.get('error_dx', 0))
                abs_ey = abs(r.get('error_dy', 0))
                if abs_ex > threshold or abs_ey > threshold:
                    exceed_count += 1
            for col, val in enumerate(row_data):
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col >= 5 and val not in ("", "错误"):
                    try:
                        if abs(float(val)) > threshold:
                            item.setBackground(QColor(255, 230, 230))
                    except ValueError:
                        pass
                self.result_table.setItem(row, col, item)

        # 汇总
        error_count = summary.get("errors", 0)
        error_note = f" | 失败: {error_count}条" if error_count > 0 else ""
        if "error" in summary:
            self.summary_label.setText(f"错误: {summary['error']}")
        else:
            self.summary_label.setText(
                f"参数表测试完成 | MAE_X: {summary.get('MAE_X', 0):.6f} | "
                f"MAE_Y: {summary.get('MAE_Y', 0):.6f} | "
                f"RMSE_X: {summary.get('RMSE_X', 0):.6f} | "
                f"RMSE_Y: {summary.get('RMSE_Y', 0):.6f}"
                f"{error_note}"
            )
        self.test_status.setText(
            f"参数表测试完成, 共{summary.get('total', 0)}条, "
            f"成功{summary.get('tested', 0)}条{error_note}"
        )

        # 显示统计信息
        pass_count = valid_count - exceed_count
        pass_rate = (pass_count / valid_count * 100) if valid_count > 0 else 0
        self.stats_label.setText(
            f"总测试数据: {len(results)} 条  |  "
            f"成功: {valid_count} 条  |  "
            f"超出阈值(>{threshold:.4f}): {exceed_count} 条  |  "
            f"通过率: {pass_rate:.2f}%"
        )
        self.stats_label.setVisible(True)
        self.result_table.setUpdatesEnabled(True)

        self.last_test_results = results
        self.last_test_summary = summary
        self.btn_export_log.setEnabled(True)

        # 自动选中第一行，触发预览联动（步骤5）
        if results:
            self.result_table.setCurrentCell(0, 0)

    def _on_csv_test_error(self, msg):
        if self.csv_test_thread is not None:
            self.csv_test_thread.deleteLater()
            self.csv_test_thread = None
        self.test_progress.setVisible(False)
        self.btn_test_csv.setEnabled(True)
        self.btn_test_batch.setEnabled(True)
        self.test_status.setText(f"参数表测试出错: {msg}")
        try:
            from engine.error_logger import log_message, get_session_log_path
            log_message(f"CSV参数表测试线程报错: {msg}", level="ERROR")
            log_path = get_session_log_path()
        except Exception:
            log_path = "error_logs/"
        QMessageBox.critical(
            self, "错误",
            f"参数表测试失败:\n{msg}\n\n错误已记录到日志:\n{log_path}"
        )

    # ====================================================================
    #  步骤3: 可视化输出路径选择
    # ====================================================================

    def _on_browse_viz_path(self):
        path = QFileDialog.getExistingDirectory(self, "选择可视化输出目录")
        if path:
            self.viz_path_edit.setText(path)

    # ====================================================================
    #  步骤4: 预览区拼接图辅助方法
    # ====================================================================

    def _make_patch_grid(self, patches_np):
        """
        将 [8, 3, 32, 32] numpy patch 排列为 2行×4列 的 RGB 图像。
        每个 patch 反归一化后缩放到 64×64。
        """
        cell = 64
        rows, cols = 2, 4
        grid = np.zeros((rows * cell, cols * cell, 3), dtype=np.uint8)
        for i in range(min(8, patches_np.shape[0])):
            gray = patches_np[i, 0]  # 单通道 [32, 32]
            gray_u8 = np.clip((gray * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)
            gray_big = cv2.resize(gray_u8, (cell, cell), interpolation=cv2.INTER_NEAREST)
            rgb = cv2.cvtColor(gray_big, cv2.COLOR_GRAY2RGB)
            r, c = divmod(i, cols)
            grid[r*cell:(r+1)*cell, c*cell:(c+1)*cell] = rgb
        return grid

    def _make_heatmap_grid(self, heatmaps_np):
        """
        将 [8, 32, 32] numpy 热力图排列为 2行×4列 的伪彩色 RGB 图像。
        每个热力图归一化后用 COLORMAP_JET 上色，缩放到 64×64。
        """
        cell = 64
        rows, cols = 2, 4
        grid = np.zeros((rows * cell, cols * cell, 3), dtype=np.uint8)
        for i in range(min(8, heatmaps_np.shape[0])):
            hm = heatmaps_np[i].astype(np.float32)
            hm_min, hm_max = hm.min(), hm.max()
            hm_norm = ((hm - hm_min) / (hm_max - hm_min + 1e-8) * 255).astype(np.uint8)
            hm_color = cv2.applyColorMap(hm_norm, cv2.COLORMAP_JET)  # BGR
            hm_big = cv2.resize(hm_color, (cell, cell), interpolation=cv2.INTER_NEAREST)
            hm_rgb = cv2.cvtColor(hm_big, cv2.COLOR_BGR2RGB)
            r, c = divmod(i, cols)
            grid[r*cell:(r+1)*cell, c*cell:(c+1)*cell] = hm_rgb
        return grid

    def _resize_to_height(self, img, target_h):
        """等比缩放图像到指定高度，返回 RGB numpy。"""
        h, w = img.shape[:2]
        if h == target_h:
            return img
        new_w = max(1, int(w * target_h / h))
        return cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_LINEAR)

    def _display_preview_array(self, rgb_array):
        """将 numpy RGB 数组显示到 preview_label（保持整数倍锐利放大）。"""
        h, w = rgb_array.shape[:2]
        pw = self.preview_label.width()
        ph = self.preview_label.height()
        # 先用整数倍放大（如有余量），再做一次 fit 缩放
        scale = max(1, min(pw // w, ph // h))
        disp = cv2.resize(rgb_array, (w * scale, h * scale),
                          interpolation=cv2.INTER_NEAREST)
        disp = np.ascontiguousarray(disp)
        dh, dw, dc = disp.shape
        qimg = QImage(disp.data, dw, dh, dw * dc, QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimg)
        pixmap.setDevicePixelRatio(1.0)
        self.preview_label.setScaledContents(False)
        self.preview_label.setPixmap(pixmap)

    def _build_test_preview_image(self, result):
        """
        生成三栏横向拼接预览图（原图+角点 | patch网格 | 热力图网格）。
        任一栏数据缺失时优雅降级，仅显示有数据的栏。
        返回 numpy RGB 图像，失败返回 None。
        """
        try:
            image = result.get('image')
            if image is None:
                return None

            # 左栏：原图 + 真实角点(绿叉) + 预测角点(红圆)
            display = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            for x, y in list(result.get('outer_corners', [])) + \
                         list(result.get('inner_corners', [])):
                cv2.drawMarker(display, (int(round(x)), int(round(y))),
                               (0, 200, 0), cv2.MARKER_CROSS, 8, 1)
            for x, y in result.get('pred_corners', []):
                cv2.circle(display, (int(round(x)), int(round(y))),
                           3, (255, 50, 50), 1)

            target_h = display.shape[0]
            columns = [display]

            # 中栏：patch 网格
            patches_np = result.get('patches_input')
            if patches_np is not None:
                pg = self._make_patch_grid(patches_np)
                columns.append(self._resize_to_height(pg, target_h))

            # 右栏：热力图网格
            hm_np = result.get('heatmaps_np')
            if hm_np is not None:
                hg = self._make_heatmap_grid(hm_np)
                columns.append(self._resize_to_height(hg, target_h))

            if len(columns) == 1:
                return columns[0]

            sep = np.full((target_h, 2, 3), 180, dtype=np.uint8)
            parts = []
            for i, col in enumerate(columns):
                if i > 0:
                    parts.append(sep)
                parts.append(col)
            return np.hstack(parts)
        except Exception:
            return None

    # ====================================================================
    #  步骤5: 表格行点击联动预览
    # ====================================================================

    def _on_result_row_changed(self, row, col, prev_row, prev_col):
        """用户点击测试结果表格某行时，预览区切换到对应用例的拼接图。"""
        if not self.last_test_results or row < 0:
            return
        if row >= len(self.last_test_results):
            return
        result = self.last_test_results[row]
        if 'image' not in result:
            return
        preview_img = self._build_test_preview_image(result)
        if preview_img is not None:
            self._display_preview_array(preview_img)
        self.preview_info.setText(self._build_test_info_text(result))

    def _build_test_info_text(self, result):
        """构建测试用例的详细信息文本，显示在预览区下方。"""
        lines = []
        lines.append(f"文件: {result.get('filename', '当前预览')}")
        lines.append(
            f"真实偏移: ({result.get('true_dx', 0):+.4f}, "
            f"{result.get('true_dy', 0):+.4f})"
        )
        lines.append(
            f"预测偏移: ({result.get('pred_dx', 0):+.4f}, "
            f"{result.get('pred_dy', 0):+.4f})"
        )
        err_dx = result.get('error_dx', 0)
        err_dy = result.get('error_dy', 0)
        threshold = self.error_threshold_spin.value()
        pass_str = "✓ 通过" if (abs(err_dx) <= threshold and abs(err_dy) <= threshold) \
            else "✗ 超出阈值"
        lines.append(f"误差:     ({err_dx:+.4f}, {err_dy:+.4f})  {pass_str}")

        # HRNet 模型元信息
        if not self.use_xie_method.isChecked() and self.tester.model is not None:
            info = self.tester.model_info
            lines.append("─" * 38)
            lines.append(f"模型: {os.path.basename(info.get('path', ''))}")
            lines.append(f"参数量: {info.get('params', 0):,}")
            lines.append(f"设备: {info.get('device', '')}")
            has_naam = getattr(self.tester.model, 'has_naam', False)
            lines.append(f"NAAM: {'启用' if has_naam else '未包含'}")
            if has_naam:
                try:
                    import torch
                    import torch.nn.functional as F
                    temp = F.softplus(self.tester.model.softmax_temperature).item() + 3.0
                    lines.append(f"Softmax温度: {temp:.2f}")
                except Exception:
                    pass
            lines.append(f"LRSF解码: {'启用' if self.tester.use_lrsf else '关闭'}")
            if info.get('compat_note'):
                lines.append(f"备注: {info['compat_note']}")

        return "\n".join(lines)