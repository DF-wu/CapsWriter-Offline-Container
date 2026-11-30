# coding: utf-8
"""
WebSocket 连接管理模块

提供 WebSocketManager 类用于管理与服务端的 WebSocket 连接，
包括连接建立、重连、消息发送和连接状态检查。
"""

from __future__ import annotations

import json
import math
import os
import inspect
from typing import TYPE_CHECKING, Optional

import websockets
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK

from config_client import ClientConfig as Config
from core.protocol import AudioMessage, RecognitionMessage
from fork_client.settings import websocket_url
from ..state import console
from .. import logger
import asyncio


CLIENT_WEBSOCKET_SEND_TIMEOUT_ENV = "CAPSWRITER_CLIENT_WEBSOCKET_SEND_TIMEOUT"
DEFAULT_CLIENT_WEBSOCKET_SEND_TIMEOUT_SECONDS = 30.0
CLIENT_WEBSOCKET_MAX_MESSAGE_BYTES = 16 * 1024 * 1024
CLIENT_WEBSOCKET_MAX_QUEUED_MESSAGES = 4


def client_websocket_send_timeout_seconds() -> float:
    raw = os.environ.get(CLIENT_WEBSOCKET_SEND_TIMEOUT_ENV, "").strip()
    if not raw:
        return DEFAULT_CLIENT_WEBSOCKET_SEND_TIMEOUT_SECONDS
    try:
        timeout = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"{CLIENT_WEBSOCKET_SEND_TIMEOUT_ENV} must be a number"
        ) from exc
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"{CLIENT_WEBSOCKET_SEND_TIMEOUT_ENV} must be > 0")
    return timeout


if TYPE_CHECKING:
    from core.client.state import ClientState
    from ..app import CapsWriterClient


class CommunicationError(Exception):
    """通信层通用异常"""
    pass


class WebSocketManager:
    """
    WebSocket 连接管理器

    负责管理与识别服务端的 WebSocket 连接，提供自动重连和
    错误处理功能。

    Attributes:
        app: 客户端 App 实例
        max_retries: 最大重试次数
    """

    def __init__(self, app: CapsWriterClient):
        """
        初始化 WebSocket 管理器

        Args:
            app: 客户端 App 实例
        """
        self.app = app
        self._connect_fail_logged = False  # 断联后只记一次失败日志

    @property
    def state(self) -> ClientState:
        """快捷访问状态单例"""
        return self.app.state
    
    @property
    def is_connected(self) -> bool:
        """检查是否已连接"""
        return self.state.is_connected
    
    async def connect(self) -> bool:
        """
        建立 WebSocket 连接

        尝试连接到配置的服务端地址，如果失败会自动重试。

        Returns:
            连接是否成功
        """
        # 如果已连接，直接返回
        if self.is_connected:
            return True

        # 清理旧连接
        if self.state.websocket is not None:
            self._detach(self.state.websocket)

        url = f"{Config.addr}:{Config.port}"

        try:
            url = websocket_url(Config.addr, Config.port)
            if not self._connect_fail_logged:
                logger.debug(f"正在连接服务端 {url}")

            kwargs = dict(
                uri=url,
                subprotocols=["binary"],
                max_size=CLIENT_WEBSOCKET_MAX_MESSAGE_BYTES,
                max_queue=CLIENT_WEBSOCKET_MAX_QUEUED_MESSAGES,
                open_timeout=4,
                close_timeout=1,
            )

            # Proxy support was added in websockets 15. Detect the parameter
            # rather than forwarding it to older event-loop socket APIs.
            if "proxy" in inspect.signature(websockets.connect).parameters:
                kwargs["proxy"] = None  
            
            self.state.websocket = await websockets.connect(**kwargs)

            console.print(f'[bold green]已连接服务端: {url}[/bold green]\n')
            logger.info(f"WebSocket 建立成功: {url}")
            self._connect_fail_logged = False
            return True

        except (ConnectionRefusedError, TimeoutError):
            if not self._connect_fail_logged:
                logger.debug(f"连接服务端 {url} 被拒绝或超时")
        except Exception as e:
            if not self._connect_fail_logged:
                logger.debug(f"连接服务端 {url} 失败: {e}")

        if not self._connect_fail_logged:
            console.print(
                f"無法連線至 {url}；將自動重試。請從托盤開啟「設定」測試連線，"
                "確認 Server 主機、6016 連接埠及防火牆。",
                markup=False,
            )
            self._connect_fail_logged = True
        
        return False
    
    async def send(self, message: AudioMessage) -> bool:
        """
        发送消息到服务端
        
        Args:
            message: 要发送的 AudioMessage 对象
            
        Returns:
            发送是否成功
        """
        if not self.is_connected:
            logger.warning("无法发送消息：WebSocket 未连接")
            return False
        
        websocket = self.state.websocket
        try:
            timeout = client_websocket_send_timeout_seconds()
            await asyncio.wait_for(
                websocket.send(message.to_json()),
                timeout=timeout,
            )
            return True

        except asyncio.TimeoutError as error:
            self._detach(websocket)
            if websocket is not None:
                try:
                    await websocket.close()
                except Exception:
                    pass
            raise CommunicationError(
                f"发送消息超时 ({timeout:g}s)，连接已关闭"
            ) from error
            
        except (websockets.exceptions.ConnectionClosedError, websockets.exceptions.ConnectionClosedOK):
            self._detach(websocket)
            raise CommunicationError("发送失败：连接已断开")
            
        except Exception as e:
            raise CommunicationError(f"发送消息时发生未知错误: {e}")
    
    async def receive(self) -> Optional[RecognitionMessage]:
        """
        接收服务端消息
        
        Returns:
            解析后的 RecognitionMessage 对象，如果失败返回 None
        """
        if not self.is_connected:
            logger.warning("无法接收消息：WebSocket 未连接")
            return None
        
        websocket = self.state.websocket
        try:
            raw_message = await websocket.recv()
            if self.state.websocket is not websocket:
                return None
            data = json.loads(raw_message)
            return RecognitionMessage.from_dict(data)
            
        except (websockets.exceptions.ConnectionClosedError, websockets.exceptions.ConnectionClosedOK):
            self._detach(websocket)
            raise CommunicationError("接收失败：连接已断开")
            
        except json.JSONDecodeError as e:
            raise CommunicationError(f"消息解析失败: {e}")
            
        except Exception as e:
            raise CommunicationError(f"接收消息时发生未知错误: {e}")
    
    def _detach(self, websocket) -> None:
        if self.state.websocket is websocket:
            self.state.websocket = None
            self.state.audio_files.clear()
            self.state.clear_output_targets()

    async def close(self) -> None:
        """关闭 WebSocket 连接"""
        websocket = self.state.websocket
        if websocket is not None:
            try:
                await websocket.close()
            finally:
                self._detach(websocket)
            logger.info("WebSocket 连接已关闭")

    def close_sync(self) -> None:
        """
        从同步上下文（如 teardown）关闭连接
        
        使用 run_coroutine_threadsafe 安全地将关闭操作调度到已有的事件循环。
        如果事件循环未运行，则直接置空连接引用。
        """
        if self.state.websocket is None:
            return

        loop = self.app.loop
        if loop and loop.is_running():
            asyncio.run_coroutine_threadsafe(self.close(), loop)
            logger.debug("已调度 WebSocket 关闭（threadsafe）")
        else:
            # 事件循环已停止，直接清空引用
            self._detach(self.state.websocket)
            logger.debug("事件循环已停，直接置空 WebSocket 引用")
