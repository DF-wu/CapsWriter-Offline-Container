# coding: utf-8
"""
快捷键任务模块

管理单个快捷键的录音任务状态
"""

from __future__ import annotations
import asyncio
import time
from threading import Event, Lock
from typing import TYPE_CHECKING, Optional

from . import logger
from core.tools.my_status import Status
 
if TYPE_CHECKING:
    from core.client.shortcut.shortcut_config import Shortcut
    from core.client.state import ClientState
    from core.client.audio.recorder import AudioRecorder
    from core.client.app import CapsWriterClient



class ShortcutTask:
    """
    单个快捷键的录音任务

    跟踪每个快捷键独立的录音状态，防止互相干扰。
    """

    def __init__(self, app: CapsWriterClient, shortcut: Shortcut, recorder_class=None):
        """
        初始化快捷键任务

        Args:
            app: 客户端 App 实例
            shortcut: 快捷键配置
            recorder_class: AudioRecorder 类（可选，用于延迟导入）
        """
        self.app = app
        self.shortcut = shortcut
        self._recorder_class = recorder_class

        # 任务状态
        self.task: Optional[asyncio.Task] = None
        self._lifecycle_lock = Lock()
        self.busy_press_time: Optional[float] = None
        self.recording_start_time: float = 0.0
        self.is_recording: bool = False

        # hold_mode 状态跟踪
        self.pressed: bool = False
        self.released: bool = True
        self.event: Event = Event()

        # 线程池（用于 countdown）
        self.pool = None

        # 录音状态动画
        self._status = Status('开始录音', spinner='point')

    @property
    def state(self) -> ClientState:
        """快捷访问状态单例"""
        return self.app.state

    def _get_recorder(self) -> AudioRecorder:
        """获取 AudioRecorder 实例"""
        if self._recorder_class is None:
            from core.client.audio.recorder import AudioRecorder
            self._recorder_class = AudioRecorder
        return self._recorder_class(self.app)

    def launch(self) -> bool:
        """Admit a trigger only when the microphone recorder is available."""
        loop = self.app.loop
        if loop is None or loop.is_closed():
            return False

        with self._lifecycle_lock:
            owner = object()
            if not self.state.claim_recording(owner):
                logger.warning("上一段錄音仍在結束，請稍後再試")
                return False

            try:
                from core.tools.window_detector import get_foreground_window_identity

                recorder = self._get_recorder()
                started = time.time()
                begin = {
                    'type': 'begin',
                    'time': started,
                    'output_target': get_foreground_window_identity(),
                }
                self.recording_start_time = started
                self.is_recording = True
                self._status.start()
                loop.call_soon_threadsafe(self._launch_on_loop, owner, recorder, begin)
                self.state.start_recording(started)
            except Exception:
                self.is_recording = False
                self.state.release_recording(owner)
                self._status.stop()
                logger.exception("無法啟動錄音")
                return False

        logger.info(f"[{self.shortcut.key}] 触发：开始录音")
        return True

    def _launch_on_loop(self, owner, recorder, begin) -> None:
        self.state.queue_in.put_nowait(begin)
        self.task = self.app.loop.create_task(recorder.record_and_send())
        self.task.add_done_callback(lambda task: self._recording_done(owner, task))

    def _recording_done(self, owner: object, task: asyncio.Task) -> None:
        # An asyncio.Task completes only after its coroutine's cancellation
        # cleanup. It can also be cancelled before ever starting the recorder.
        with self._lifecycle_lock:
            self.state.stop_recording()
            while not self.state.queue_in.empty():
                item = self.state.queue_in.get_nowait()
                if item['type'] == 'data':
                    self.state.release_audio_chunk()
                self.state.queue_in.task_done()
            self.task = None
            self.is_recording = False
            self.state.release_recording(owner)
            self._status.stop()

        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("錄音工作失敗", exc_info=error)

    def cancel(self) -> None:
        """Stop capture and cancel the owning coroutine on its loop."""
        with self._lifecycle_lock:
            if not self.is_recording:
                return
            self.is_recording = False
            self.state.stop_recording()
            self._status.stop()
            self.app.loop.call_soon_threadsafe(self._cancel_on_loop)

    def _cancel_on_loop(self) -> None:
        if self.task is not None:
            self.task.cancel()

    def finish(self) -> None:
        """Seal capture and enqueue the end marker after admitted audio."""
        with self._lifecycle_lock:
            if not self.is_recording:
                return
            self.is_recording = False
            self.state.stop_recording()
            self._status.stop()
            self.app.loop.call_soon_threadsafe(self._finish_on_loop, time.time())

        if self.shortcut.is_toggle_key() and not self.shortcut.suppress:
            self._restore_key()

    def _finish_on_loop(self, finished: float) -> None:
        if self.task is not None and not self.task.done():
            self.state.queue_in.put_nowait({'type': 'finish', 'time': finished})

    def _restore_key(self) -> None:
        """恢复按键状态（防自捕获逻辑由 ShortcutManager 处理）"""
        # 通知管理器执行 restore
        # 防自捕获：管理器会设置 flag 再发送按键
        manager = self._manager_ref()
        if manager:
            logger.debug(f"[{self.shortcut.key}] 自动恢复按键状态 (suppress={self.shortcut.suppress})")
            manager.schedule_restore(self.shortcut.key)
        else:
            logger.warning(f"[{self.shortcut.key}] manager 引用丢失，无法 restore")
