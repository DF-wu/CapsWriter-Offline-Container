# coding: utf-8
"""
文本输出模块

提供 TextOutput 类用于将识别结果输出到当前窗口。
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import platform
from typing import Optional
import re

import keyboard

from config_client import ClientConfig as Config
from core.client.clipboard import paste_text
from core.tools.window_detector import get_active_window_info, get_foreground_window_identity
from . import logger


# 语义字符计数模式：匹配中文字、英文单词、数字
# 中文字（含日韩等）各算 1 个语义单元，英文连续字母算 1 个，连续数字算 1 个
_SEMANTIC_UNIT_RE = re.compile(
    r'[一-鿿㐀-䶿豈-﫿]'
    r'|[a-zA-Z]+'
    r'|\d+'
)


def _get_pynput_keyboard():
    """Load the desktop backend only when simulated input is actually used."""

    from pynput import keyboard as pynput_keyboard

    return pynput_keyboard


def count_semantic_units(text: str) -> int:
    """计算语义字符数：中文字=1，英文单词=1，数字=1"""
    return len(_SEMANTIC_UNIT_RE.findall(text))



class OutputTarget:
    """Track injection into the window that had focus at the start of dictation."""

    def __init__(self, window: tuple[int, int] | None):
        self.window = window
        self.active = True
        self.emitted = False
        self.blocked = False

    def allows_input(self) -> bool:
        if not self.active or self.blocked:
            return False
        if (
            (self.window is None and platform.system() == "Windows")
            or (self.window is not None and get_foreground_window_identity() != self.window)
        ):
            self.blocked = True
            return False
        return True


_output_target: ContextVar[OutputTarget | None] = ContextVar("dictation_output_target", default=None)


@contextmanager
def target_output(target: OutputTarget):
    """Pass the target through normal output and LLM output worker threads."""
    token = _output_target.set(target)
    try:
        yield
    finally:
        target.active = False
        _output_target.reset(token)


def allows_target_input() -> bool:
    target = _output_target.get()
    return target is None or target.allows_input()


class TextOutput:
    """
    文本输出器
    
    提供文本输出功能，支持模拟打字和粘贴两种方式。
    """
    
    @staticmethod
    def strip_punc(text: str) -> str:
        """
        消除末尾最后一个标点

        语义字符数不超过 trash_punc_thresh 时去除末尾标点，
        超过时保留标点（长句正常说话场景）。
        在 trash_punc_apps 指定的应用中，不受阈值限制，必定去除。

        Args:
            text: 原始文本

        Returns:
            处理后的文本
        """
        if not text or not Config.trash_punc:
            return text

        # 检查是否在强制去标点的应用中
        force_strip = False
        if Config.trash_punc_apps:
            process_name = get_active_window_info().get('process_name', '').lower()
            if any(app.lower() == process_name for app in Config.trash_punc_apps):
                force_strip = True

        if not force_strip and Config.trash_punc_thresh > 0 and count_semantic_units(text) > Config.trash_punc_thresh:
            return text

        clean_text = re.sub(f"(?<=.)[{Config.trash_punc}]$", "", text)
        return clean_text
    
    async def output(self, text: str, paste: Optional[bool] = None) -> None:
        """
        输出识别结果
        
        根据配置选择使用模拟打字或粘贴方式输出文本。
        
        Args:
            text: 要输出的文本
            paste: 是否使用粘贴方式（None 表示使用配置值）
        """
        if not text:
            return
        
        # 确定输出方式
        if paste is None:
            paste = Config.paste
        
        if paste:
            await self._paste_text(text)
        else:
            self._type_text(text)
    
    async def _paste_text(self, text: str) -> None:
        """
        通过粘贴方式输出文本
        
        Args:
            text: 要粘贴的文本
        """
        target = _output_target.get()
        pasted = await paste_text(
            text, restore_clipboard=Config.restore_clip, allow_paste=allows_target_input
        )
        if pasted:
            if target is not None:
                target.emitted = True
        else:
            # A rich or unavailable clipboard can be left intact by typing.
            self._type_text(text)

    @staticmethod
    def _type_text(text: str) -> None:
        """
        通过模拟打字方式输出文本

        Windows 保留 keyboard.write 以兼容既有中文输入法行为；Linux
        使用当前 X11 session 的 pynput/XTest controller，避免 keyboard
        套件要求 root 与直接访问 /dev/input 的后端。

        Args:
            text: 要输出的文本
        """
        if not text or not allows_target_input():
            return

        logger.debug(f"使用打字方式输出文本，长度: {len(text)}")
        if platform.system() == 'Linux':
            pynput_keyboard = _get_pynput_keyboard()
            pynput_keyboard.Controller().type(text)
        else:
            keyboard.write(text)
        target = _output_target.get()
        if target is not None:
            target.emitted = True
