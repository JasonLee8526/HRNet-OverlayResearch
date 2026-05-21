# ==============================================================================
# engine/error_logger.py
# 功能：全局异常捕获和错误日志记录
#
# 说明：
#   提供两个层级的错误捕获能力：
#     1. sys.excepthook 钩子：捕获所有未处理的异常（包括程序崩溃时的异常）
#     2. log_exception(): 供代码主动调用，记录已捕获但需留痕的异常
#
#   日志文件存放在 ./error_logs/ 目录下，按启动时间命名，
#   同时所有错误也会追加到 error_logs/errors.log 这个滚动日志中。
# ==============================================================================

import os
import sys
import time
import traceback


# 日志目录（相对于工具根目录）
_LOG_DIR = "error_logs"
_SESSION_LOG_PATH = None  # 当前会话的日志文件路径
_ROLLING_LOG_PATH = None  # 滚动日志路径（跨会话累积）


def init_error_logger(log_dir=None):
    """
    初始化错误日志系统。

    应在程序启动时（main_gui.py的main()中）尽早调用。

    参数：
        log_dir: 日志目录路径，默认为工具根目录下的 error_logs/

    返回：
        session_log_path: 本次会话的日志文件路径
    """
    global _LOG_DIR, _SESSION_LOG_PATH, _ROLLING_LOG_PATH

    if log_dir is not None:
        _LOG_DIR = log_dir

    # 确保日志目录存在
    try:
        os.makedirs(_LOG_DIR, exist_ok=True)
    except Exception:
        # 日志目录创建失败时降级到当前目录
        _LOG_DIR = "."

    # 本次会话的日志：以启动时间命名
    session_name = f"session_{time.strftime('%Y%m%d_%H%M%S')}.log"
    _SESSION_LOG_PATH = os.path.join(_LOG_DIR, session_name)

    # 滚动日志：所有会话共享的总日志文件
    _ROLLING_LOG_PATH = os.path.join(_LOG_DIR, "errors.log")

    # 写入启动标记
    header = (
        f"\n{'=' * 80}\n"
        f"  会话启动: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"  Python: {sys.version.split()[0]}\n"
        f"  平台: {sys.platform}\n"
        f"{'=' * 80}\n"
    )
    _safe_write(_SESSION_LOG_PATH, header, mode='w')
    _safe_write(_ROLLING_LOG_PATH, header, mode='a')

    # 注册全局异常钩子
    sys.excepthook = _global_exception_hook

    return _SESSION_LOG_PATH


def log_exception(exc, context=""):
    """
    主动记录一个异常到日志文件（不会中断程序）。

    用在 try/except 块中需要记录但已处理的异常。

    参数：
        exc:     异常对象（Exception实例）
        context: 可选的上下文说明字符串，用于记录异常发生的场景
    """
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    tb_str = _format_traceback(type(exc), exc, exc.__traceback__)

    entry = (
        f"\n[{timestamp}] 捕获异常\n"
        f"  类型: {type(exc).__name__}\n"
        f"  信息: {str(exc)}\n"
    )
    if context:
        entry += f"  上下文: {context}\n"
    entry += f"{tb_str}\n"
    entry += f"{'-' * 80}\n"

    _safe_write(_SESSION_LOG_PATH, entry, mode='a')
    _safe_write(_ROLLING_LOG_PATH, entry, mode='a')


def log_message(message, level="INFO"):
    """
    记录一条普通消息到日志（非异常场景）。

    参数：
        message: 消息内容
        level:   日志等级（INFO / WARN / ERROR）
    """
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    entry = f"[{timestamp}] [{level}] {message}\n"
    _safe_write(_SESSION_LOG_PATH, entry, mode='a')
    if level in ("WARN", "ERROR"):
        _safe_write(_ROLLING_LOG_PATH, entry, mode='a')


def _global_exception_hook(exc_type, exc_value, exc_tb):
    """
    全局未捕获异常钩子。

    当程序中任何线程发生未被try/except处理的异常时，Python会调用sys.excepthook，
    我们将其替换为这个函数以确保所有崩溃都留下日志记录。
    """
    # KeyboardInterrupt不记录（用户主动终止）
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        return

    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    tb_str = _format_traceback(exc_type, exc_value, exc_tb)

    entry = (
        f"\n[{timestamp}] ★ 未捕获异常（可能导致程序崩溃） ★\n"
        f"  类型: {exc_type.__name__}\n"
        f"  信息: {str(exc_value)}\n"
        f"{tb_str}\n"
        f"{'=' * 80}\n"
    )

    _safe_write(_SESSION_LOG_PATH, entry, mode='a')
    _safe_write(_ROLLING_LOG_PATH, entry, mode='a')

    # 同时输出到标准错误流（保留原始行为）
    sys.__excepthook__(exc_type, exc_value, exc_tb)


def _format_traceback(exc_type, exc_value, exc_tb):
    """格式化异常堆栈为可读字符串"""
    try:
        lines = traceback.format_exception(exc_type, exc_value, exc_tb)
        return "  堆栈追踪:\n" + "".join("    " + line for line in lines)
    except Exception:
        return "  [堆栈追踪格式化失败]"


def _safe_write(path, content, mode='a'):
    """
    安全地写入日志文件。即使写入失败也不会抛出异常，
    避免日志系统本身成为错误源。
    """
    if path is None:
        return
    try:
        with open(path, mode, encoding='utf-8') as f:
            f.write(content)
    except Exception:
        # 最后的保险：打印到stderr，但不再抛出异常
        try:
            sys.stderr.write(f"[ErrorLogger] 日志写入失败: {path}\n")
        except Exception:
            pass


def get_session_log_path():
    """获取当前会话日志路径（供GUI显示用）"""
    return _SESSION_LOG_PATH
