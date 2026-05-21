# ==============================================================================
# main_gui.py
# 功能：套刻印记仿真图像生成工具的启动入口
#
# 使用方法：
#   python main_gui.py
#
# 依赖：
#   pip install PyQt6 numpy opencv-python
#   可选：pip install torch（用于模型测试功能）
#
# 错误日志：
#   程序启动时自动创建 error_logs/ 目录，所有未捕获的异常和主动记录的错误
#   都会写入其中。日志按会话分文件保存，同时汇总到 errors.log。
# ==============================================================================

import sys
import os

# ---- 修复OpenMP运行时冲突 ----
# NumPy(MKL)和PyTorch各自捆绑了一份libiomp5md.dll，
# 同时加载时会导致OMP Error #15崩溃。
# 必须在任何import numpy/torch之前设置此环境变量。
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 将项目根目录添加到路径（确保能import engine和ui模块）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QMessageBox
from PyQt6.QtGui import QFont

# ---------- 关键：在创建 QApplication 之前配置高DPI行为 ----------
# PyQt6 在高DPI屏幕（如4K/Retina）上默认会启用 AA_EnableHighDpiScaling，
# 这会使所有像素内容（包括我们精心生成的仿真图像）被自动放大并平滑插值，
# 导致斜边边缘看起来模糊（视觉上类似"重影"）。
#
# 我们用下面的设置让 QPixmap 在高DPI屏幕上保持原始像素大小，
# 并禁用平滑缩放策略，确保仿真图像的每个像素都被精确显示。
try:
    # PyQt6 中通过 setHighDpiScaleFactorRoundingPolicy 控制 DPI 缩放
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.Floor
    )
except (AttributeError, TypeError):
    pass

# ----- 尽早初始化错误日志系统（在创建GUI之前） -----
from engine.error_logger import init_error_logger, log_message

session_log = init_error_logger(
    log_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "error_logs")
)
print(f"[错误日志] 本次会话日志: {session_log}")

from ui.main_window import MainWindow


def main():
    try:
        app = QApplication(sys.argv)

        # 全局字体设置
        font = QFont("Microsoft YaHei", 9)  # Windows下使用微软雅黑
        app.setFont(font)

        # 全局样式
        app.setStyleSheet("""
            QMainWindow { background: #fafafa; }
            QGroupBox { font-size: 12px; }
            QTabWidget::pane { border: 1px solid #ddd; }
            QTableWidget { gridline-color: #e0e0e0; background: white; }
            QTableWidget::item { padding: 4px; color: #222; }
            QTableWidget::item:selected { background: #cce4f7; color: #000; }
            /* 表头：深底白字，与单元格视觉上清晰区分 */
            QHeaderView::section { background: #2B579A; padding: 6px 4px;
                                   border: none;
                                   border-right: 1px solid #1A4078;
                                   border-bottom: 2px solid #1A4078;
                                   color: white; font-weight: bold;
                                   font-size: 12px; }
            QHeaderView::section:last { border-right: none; }
            /* 左上角的空白交叉区域，和表头保持一致 */
            QTableCornerButton::section { background: #2B579A;
                                          border: none;
                                          border-bottom: 2px solid #1A4078; }
            QProgressBar { text-align: center; border: 1px solid #ccc;
                           border-radius: 3px; }
            QProgressBar::chunk { background: #2B579A; border-radius: 3px; }
        """)

        log_message("应用启动", level="INFO")
        window = MainWindow()
        window.show()

        exit_code = app.exec()
        log_message(f"应用正常退出 (exit_code={exit_code})", level="INFO")
        sys.exit(exit_code)
    except Exception as e:
        # 启动阶段的异常会被全局钩子捕获，这里做双重保险
        from engine.error_logger import log_exception
        log_exception(e, context="main() 启动阶段")
        # 如果GUI还没起来，用原生对话框提示
        try:
            QMessageBox.critical(None, "启动失败",
                                 f"程序启动失败:\n{e}\n\n日志: {session_log}")
        except Exception:
            print(f"[严重错误] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()