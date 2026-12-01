# coding: utf-8
"""
剪贴板工具模块

提供统一的剪贴板操作接口，包括：
1. 安全读取剪贴板（支持多种编码）
2. 安全写入剪贴板
3. 剪贴板保存/恢复上下文管理器
4. 粘贴文本（模拟 Ctrl+V）
"""
import asyncio
import platform
from collections.abc import Callable
from contextlib import contextmanager
import pyclip
from . import logger


# 支持的编码列表
CLIPBOARD_ENCODINGS = ['utf-8', 'gbk', 'utf-16', 'latin1']


def _get_pynput_keyboard():
    """Load the desktop backend only when simulated paste is requested."""

    from pynput import keyboard

    return keyboard


def safe_paste() -> str:
    """
    安全地从剪贴板读取并解码文本

    尝试多种编码方式，确保能够正确读取

    Returns:
        解码后的文本字符串，失败返回空字符串
    """
    try:
        clipboard_data = pyclip.paste()

        # 尝试多种编码方式
        for encoding in CLIPBOARD_ENCODINGS:
            try:
                return clipboard_data.decode(encoding)
            except (UnicodeDecodeError, AttributeError):
                continue

        # 如果所有编码都失败，返回空字符串
        logger.debug(f"剪贴板解码失败，尝试了编码: {CLIPBOARD_ENCODINGS}")
        return ""

    except Exception as e:
        logger.warning(f"剪贴板读取失败: {e}")
        return ""


def safe_copy(content: str) -> bool:
    """
    安全地复制内容到剪贴板

    Args:
        content: 要复制的内容

    Returns:
        是否成功
    """
    if not content:
        return False

    try:
        pyclip.copy(content)
        logger.debug(f"剪贴板写入成功，长度: {len(content)}")
        return True
    except Exception as e:
        logger.warning(f"剪贴板写入失败: {e}")
        return False


def copy_to_clipboard(content: str):
    """
    复制内容到剪贴板（兼容旧 API）

    Args:
        content: 要复制的内容
    """
    safe_copy(content)


@contextmanager
def save_and_restore_clipboard():
    """
    剪贴板保存/恢复上下文管理器

    用法:
        with save_and_restore_clipboard():
            # 在这里操作剪贴板
            pyclip.copy("临时内容")
        # 退出后剪贴板恢复原内容
    """
    original = safe_paste()
    try:
        yield
    finally:
        if original:
            pyclip.copy(original)
            logger.debug("剪贴板已恢复")


@contextmanager
def _open_windows_clipboard():
    """Lock the clipboard using a hidden window that can own clipboard data."""
    import win32clipboard
    import win32gui

    # The built-in STATIC class requires no class registration. A message-only
    # window (HWND_MESSAGE) stays invisible and cannot take foreground focus.
    owner = win32gui.CreateWindowEx(0, "STATIC", "", 0, 0, 0, 0, 0, -3, 0, 0, None)
    try:
        win32clipboard.OpenClipboard(owner)
        try:
            yield win32clipboard
        finally:
            win32clipboard.CloseClipboard()
    finally:
        win32gui.DestroyWindow(owner)


def _replace_windows_text(text: str) -> tuple[str, int] | None:
    """Replace an empty or text-only clipboard while holding Windows' lock."""
    import win32con

    text_formats = (
        win32con.CF_TEXT, win32con.CF_OEMTEXT, win32con.CF_UNICODETEXT, win32con.CF_LOCALE,
    )
    with _open_windows_clipboard() as win32clipboard:
        clipboard_format = win32clipboard.EnumClipboardFormats(0)
        has_text = clipboard_format != 0
        # CF_TEXT, CF_OEMTEXT, CF_UNICODETEXT and CF_LOCALE can be synthesized
        # from a text write. Leave richer formats intact.
        while clipboard_format:
            if clipboard_format not in text_formats:
                return None
            clipboard_format = win32clipboard.EnumClipboardFormats(clipboard_format)

        unicode_text = win32con.CF_UNICODETEXT
        original = win32clipboard.GetClipboardData(unicode_text) if has_text else ""
        win32clipboard.EmptyClipboard()
        try:
            win32clipboard.SetClipboardText(text, unicode_text)
        except Exception:
            if original:
                win32clipboard.SetClipboardText(original, unicode_text)
            raise
        return original, win32clipboard.GetClipboardSequenceNumber()


def _restore_windows_text(original: str, sequence: int) -> None:
    import win32con

    with _open_windows_clipboard() as win32clipboard:
        if win32clipboard.GetClipboardSequenceNumber() == sequence:
            win32clipboard.EmptyClipboard()
            if original:
                win32clipboard.SetClipboardText(original, win32con.CF_UNICODETEXT)


async def paste_text(
    text: str,
    restore_clipboard: bool = True,
    *,
    allow_paste: Callable[[], bool] | None = None,
) -> bool:
    """Paste text and restore a readable snapshot while our text still owns it."""
    if not text or (allow_paste is not None and not allow_paste()):
        return False

    snapshot = None
    if not restore_clipboard:
        pyclip.copy(text)
    elif platform.system() == 'Windows':
        try:
            snapshot = _replace_windows_text(text)
        except Exception:
            logger.debug("無法取得貼上所需的剪貼簿", exc_info=True)
        if snapshot is None:
            return False
    else:
        try:
            snapshot = pyclip.paste(text=True)
        except Exception:
            logger.debug("無法讀取貼上前的剪貼簿", exc_info=True)
            return False
        pyclip.copy(text)

    try:
        keyboard = _get_pynput_keyboard()
        controller = keyboard.Controller()
        modifier = keyboard.Key.cmd if platform.system() == 'Darwin' else keyboard.Key.ctrl
        if allow_paste is not None and not allow_paste():
            return False
        if isinstance(snapshot, tuple):
            import win32clipboard

            if win32clipboard.GetClipboardSequenceNumber() != snapshot[1]:
                return False
        with controller.pressed(modifier):
            controller.tap('v')
        if snapshot is not None:
            await asyncio.sleep(0.1)
        return True
    finally:
        if snapshot is not None:
            try:
                if isinstance(snapshot, tuple):
                    _restore_windows_text(*snapshot)
                elif pyclip.paste(text=True) == text:
                    pyclip.copy(snapshot)
            except Exception:
                logger.debug("無法還原剪貼簿", exc_info=True)
