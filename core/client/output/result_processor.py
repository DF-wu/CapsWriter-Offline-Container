# coding: utf-8
"""
识别结果处理模块

提供 ResultProcessor 类用于处理服务端返回的识别结果。
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import TYPE_CHECKING, Optional

from config_client import ClientConfig as Config
from core.client.state import console, websocket_is_closed
from core.protocol import RecognitionMessage

from core.client.output.text_output import OutputTarget, TextOutput, target_output
from core.tools.window_detector import get_active_window_info, get_foreground_window_identity
import keyboard
from . import logger

from core.client.udp.udp_broadcaster import broadcast_output_udp
from core.tools.zhconv import convert as zhconv_convert
from core.client.audio.file_manager import AudioFileManager
from core.client.llm.llm_write_md import write_llm_md

if TYPE_CHECKING:
    from core.client.state import ClientState
    from core.client.app import CapsWriterClient
    from core.client.hotword.manager import HotwordManager
    from core.client.diary.diary_writer import DiaryWriter



def _estimate_tokens(text: str) -> int:
    """估算文本的 token 数"""
    if not text:
        return 0
    chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    other_chars = len(text) - chinese_chars
    return int(chinese_chars / 1.5 + other_chars / 4)


async def _auto_enter(delay: float, window: tuple[int, int] | None) -> None:
    """Send Enter only while the output window still has focus."""
    await asyncio.sleep(delay)
    if window is not None and get_foreground_window_identity() != window:
        return
    try:
        keyboard.press_and_release('enter')
    except Exception:
        logger.warning("自動回車失敗", exc_info=True)


class ResultProcessor:
    """
    识别结果处理器
    
    负责处理服务端返回的识别结果：
    - 接收 WebSocket 消息
    - 执行热词替换
    - 可选地调用 LLM 进行润色
    - 输出最终文本
    - 保存录音和日记
    """
    
    def __init__(self, app: CapsWriterClient):
        """
        初始化结果处理器

        Args:
            app: 客户端 App 实例
        """
        self.app = app
        self._exit_event = asyncio.Event()
        self._stopped_event = asyncio.Event()
        self._run_task = None
        self._receive_task = None
        self._auto_enter_task = None
        self._failed_tasks: deque[str] = deque(maxlen=32)
        self._loop = asyncio.get_running_loop()  # 保存事件循环引用

    @property
    def state(self) -> ClientState:
        """快捷访问状态单例"""
        return self.app.state

    @property
    def ws(self) -> WebSocketManager:
        """快捷访问连接管理器"""
        return self.app.ws

    @property
    def hotword(self) -> HotwordManager:
        """快捷访问热词管理器"""
        return self.app.hotword

    @property
    def output(self) -> TextOutput:
        """快捷访问文本输出器"""
        return self.app.output

    @property
    def diary(self) -> DiaryWriter:
        """快捷访问日记写入器"""
        return self.app.diary

    def request_exit(self):
        """请求退出处理循环（线程安全）"""
        logger.info("收到退出请求，设置退出事件")

        # 线程安全地设置事件
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._exit_event.set)
            logger.debug("已通过 call_soon_threadsafe 设置退出事件")
        else:
            self._exit_event.set()
            logger.debug("已直接设置退出事件")

    async def stop(self) -> None:
        """在所属事件循环中停止接收、关闭连接并等待处理循环退出。"""
        self._exit_event.set()
        run_task = self._run_task
        receive_task = self._receive_task
        if receive_task is not None and not receive_task.done():
            receive_task.cancel()
        if run_task is not None and not run_task.done():
            run_task.cancel()
        await self.ws.close()
        if receive_task is not None:
            await asyncio.gather(receive_task, return_exceptions=True)
        if not self._stopped_event.is_set():
            await self._stopped_event.wait()
    
    def _format_llm_result(self, llm_result) -> str:
        """格式化 LLM 结果输出"""
        polished_text = llm_result.result
        role_name = llm_result.role_name
        processed = llm_result.processed
        token_count = llm_result.token_count
        generation_time = llm_result.generation_time  # 使用生成时间（从第一个 token 开始）

        polished_text = polished_text.replace('\n', ' ').replace('\r', ' ')
        max_display_length = 50
        if len(polished_text) > max_display_length:
            polished_text = polished_text[:max_display_length] + '...'

        role_label = f'[{role_name}]' if role_name else ''
        result_text = polished_text

        if token_count == 0 and polished_text:
            token_count = _estimate_tokens(polished_text)

        # 使用生成时间计算速度（更准确）
        if processed and generation_time > 0:
            speed = token_count / generation_time if token_count > 0 else 0
            speed_label = f'    {speed:.1f} tokens/s' if speed > 0 else ''
        else:
            speed_label = ''

        return f'    模型结果{role_label}：{result_text}{speed_label}'
    
    def _log_modifier_key_state(self) -> None:
        """
        检测并记录当前按下的所有键
        
        用于调试按键卡住问题。
        """
        try:
            import keyboard
            
            # 获取所有当前按下的键
            pressed_keys = keyboard._pressed_events
            
            # if pressed_keys:
            key_names = list(pressed_keys.keys())
            logger.debug(f"当前按下的键: {key_names}")
                
        except Exception as e:
            logger.debug(f"检测按键状态失败: {e}")
    
    async def start(self) -> None:
        """开启工作循环（含自动重联）"""
        self._run_task = asyncio.current_task()
        try:
            try:
                while not self._exit_event.is_set():
                    # 1. 尝试连接，失败则等待退出或重试期限。
                    if not await self.ws.connect():
                        try:
                            await asyncio.wait_for(self._exit_event.wait(), timeout=2)
                        except asyncio.TimeoutError:
                            pass
                        continue

                    # 2. 消息接收循环
                    while not self._exit_event.is_set():
                        try:
                            self._receive_task = asyncio.create_task(self.ws.receive())
                            message = await self._receive_task
                            if message is None:
                                break
                            await self._handle_message(message)
                        except asyncio.CancelledError:
                            if self._exit_event.is_set():
                                break
                            raise
                        except Exception as e:
                            logger.debug(f"连接异常中断: {e}")
                            break
                        finally:
                            self._receive_task = None

                    if not self._exit_event.is_set():
                        console.print(f'[bold red]已断开服务端连接[/bold red]\n')
                    if getattr(Config, 'mic_live_preview', False):
                        self.state.transcripts.clear_preview()
                    self._cleanup()
            except asyncio.CancelledError:
                if not self._exit_event.is_set():
                    raise
        finally:
            self._cancel_auto_enter()
            if getattr(Config, 'mic_live_preview', False):
                self.state.transcripts.clear_preview()
            self._run_task = None
            self._stopped_event.set()
            

    def _cancel_auto_enter(self) -> None:
        if self._auto_enter_task is not None:
            self._auto_enter_task.cancel()
            self._auto_enter_task = None

    async def _handle_message(self, message: Optional[RecognitionMessage]) -> None:
        """处理接收到的消息"""
        if message is None:
            return

        # A worker can fail before the microphone has sent the final chunk.
        # Never treat a later fragment of that recording as a new dictation.
        if message.task_id in self._failed_tasks:
            return
        if message.error_code:
            self._failed_tasks.append(message.task_id)
            self.state.transcripts.clear_preview(message.task_id)
            self._cancel_auto_enter()
            self.state.pop_output_target(message.task_id)
            self.state.pop_audio_file(message.task_id)
            reason = (
                "錄音超過伺服器時長上限，請分段錄音。"
                if message.error_code == "websocket_task_audio_limit_exceeded"
                else "伺服器辨識失敗，請檢查服務狀態後重試。"
            )
            logger.warning(reason)
            console.print(reason, style="red", markup=False)
            return

        # 使用 text 字段（简单拼接结果，用于语音输入）
        text = message.text
        original_text = text  # 保存原始识别结果
        delay = message.time_complete - message.time_submit

        if message.is_final:
            logger.info(f"收到最终识别结果: {text}, 时延: {delay:.2f}s")
        else:
            logger.debug(
                f"接收到识别结果，文本: {text[:50]}{'...' if len(text) > 50 else ''}, "
                f"时延: {delay:.2f}s"
            )

        # 如果非最终结果，继续等待
        if not message.is_final:
            if original_text.strip() and getattr(Config, 'mic_live_preview', False):
                self.state.transcripts.update_preview(message.task_id, original_text)
            return

        self.state.transcripts.clear_preview(message.task_id)
        self._cancel_auto_enter()
        capture_window = self.state.pop_output_target(message.task_id)
        entry_number = self.state.transcripts.begin(original_text)

        # 繁体转换
        if Config.traditional_convert:
            try:
                text = zhconv_convert(text, Config.traditional_locale)
            except Exception as e:
                logger.warning(f"繁体转换失败: {e}")

        # 1. 音素检索，热词替换
        hotword_start = time.monotonic()
        matched_hotwords = []
        potential_hotwords = []
        if Config.hot or Config.llm_enabled:
            correction_result = self.hotword.get_phoneme_corrector().correct(text, k=10)
            potential_hotwords = correction_result.similars
            if Config.hot:
                text = correction_result.text
                matched_hotwords = correction_result.matches

        # 2. 去掉末尾符号
        text = TextOutput.strip_punc(text)

        # 3. 正则替换
        if Config.hot_rule:
            text = self.hotword.get_rule_corrector().substitute(text)
        hotword_elapsed = time.monotonic() - hotword_start

        # 保存最近一次识别结果
        self.state.last_recognition_text = text

        # 控制台输出：时延 + 热词时延合并到一行
        hotword_label = f'  热词时延: {hotword_elapsed:.2f}s' if Config.hot else ''
        console.print(f'    转录时延：{delay:.2f}s{hotword_label}')

        # 先显示原始识别结果
        original_text_stripped = TextOutput.strip_punc(original_text)
        console.print(f'    识别结果：{original_text_stripped}', style="green", markup=False)

        # 如果发生了热词替换，显示替换后的结果
        if original_text_stripped != text:
            console.print(f'    热词替换：{text}', style="cyan", markup=False)
            logger.debug(f"热词替换后: {text[:50]}{'...' if len(text) > 50 else ''}")

        # 1. 显示完全匹配/已替换的热词
        if matched_hotwords and Config.hot:
            # 提取热词文本 (现为 (原词, 热词, 分数))
            replaced_info = [f"{origin}->{hw}" for origin, hw, _score in matched_hotwords]
            console.print(f'    完全匹配：{", ".join(replaced_info)}', markup=False)

        # 2. 潜在热词记录到 log
        if potential_hotwords and Config.hot:
            replaced_set = {hw for origin, hw, score in matched_hotwords}
            potential_matches = [(origin, hw, score) for origin, hw, score in potential_hotwords if hw not in replaced_set]
            if potential_matches:
                log_str = "; ".join([f"{origin}->{hw}({score:.2f})" for origin, hw, score in potential_matches])
                logger.debug(f"潜在热词: {log_str}")

        # 窗口兼容性检测
        paste = Config.paste
        process_name = get_active_window_info().get('process_name', '')
        logger.debug(f"当前活动窗口: {process_name}")
        if any(app.lower() == process_name.lower() for app in Config.paste_apps):
            paste = True
            logger.debug(f"检测到兼容性应用: {process_name}，使用粘贴模式")

        output_target = OutputTarget(capture_window)
        llm_result = None
        recovery = None
        try:
            with target_output(output_target):
                if Config.llm_enabled and text.strip() and output_target.allows_input():
                    llm_result = await self.app.llm.process_and_output(
                        text, paste=paste, matched_hotwords=potential_hotwords
                    )
                elif text.strip():
                    await self.output.output(text, paste=paste)
                    if output_target.emitted:
                        self.state.set_output_text(text)
                    broadcast_output_udp(text)
        except Exception:
            recovery = "自動輸入失敗"
            logger.warning(recovery, exc_info=True)

        if output_target.blocked:
            recovery = "無法確認原目標視窗"
        interrupted = llm_result and llm_result.processed and self.app.llm.monitor.should_stop()
        result = llm_result.result if llm_result and llm_result.result else text
        if recovery:
            status = recovery
        elif interrupted:
            status = "輸出已中斷"
        elif output_target.emitted:
            status = "已傳送輸入指令"
        else:
            status = "未傳送輸入指令"
        self.state.transcripts.finish(entry_number, result, status)
        if recovery:
            message_text = f"{recovery}，請核對目標文字，並從系統匣的「最近逐字稿」取回結果。"
            console.print(message_text)
            logger.info(message_text)

        if output_target.emitted and not recovery and not interrupted:
            for app, delay in Config.enter_apps:
                if app.lower() == process_name.lower():
                    self._auto_enter_task = asyncio.create_task(_auto_enter(delay, capture_window))
                    break

        # 保存录音与写入 md 文件
        file_audio = None
        if Config.save_audio:
            # 重命名音频文件
            file_path = self.state.pop_audio_file(message.task_id)
            if file_path:
                file_manager = AudioFileManager()
                file_manager.file_path = file_path
                file_audio = file_manager.rename(text, message.time_start)

            # 写入日记
            self.diary.write(text, message.time_start, file_audio)

        # LLM 结果显示和保存
        if Config.llm_enabled and llm_result and llm_result.processed:
            console.print(self._format_llm_result(llm_result), markup=False)
            write_llm_md(
                llm_result.input_text,
                llm_result.result,
                llm_result.role_name,
                message.time_start,
                file_audio
            )

        # 检测修饰键状态（调试用）
        self._log_modifier_key_state()

        console.line()
    
    def _cleanup(self) -> None:
        """清理资源"""
        if self.state.websocket is not None:
            try:
                if websocket_is_closed(self.state.websocket):
                    self.state.websocket = None
                    logger.debug("WebSocket 连接已清理")
            except Exception:
                self.state.websocket = None
