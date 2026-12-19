# coding: utf-8
"""
语音识别处理模块

处理音频片段的识别、去重和拼接。支持两种拼接策略：
1. text (简单拼接): 基于文本重叠匹配，不依赖时间戳
2. text_accu (精确拼接): 基于时间戳去重，用于字幕生成
"""

import re
import time
from config_server import ServerConfig
from core.server.state import WorkerState, console
from core.server.schema import Task, Result, RecognitionSession
from core.server.formatter import TextFormatter
from core.tools.token_sync import sync_tokens_from_text
from core.server.engines.base import EngineCapabilities
from core.server.privacy import transcript_logging, transcript_logging_enabled
from fork_server.inference_client import InferenceClient
from fork_server.cohere import estimated_timings
from fork_server.model_policy import COHERE_MODELS
from .audio import process_audio_task
from . import logger

# 导入拆分后的算法子包
from core.server.merger import (
    merge_by_text,
    merge_tokens_by_sequence_matcher,
    process_tokens_safely,
    tokens_to_text,
)


def decode_segment(recognizer, aligner, samples, *, sample_rate, source, context, language):
    if isinstance(recognizer, InferenceClient):
        return recognizer.recognize(
            samples, sample_rate=sample_rate, source=source, context=context,
            language=language, log_transcript=transcript_logging_enabled(),
        )

    stream = recognizer.create_stream()
    stream.accept_waveform(sample_rate, samples)
    recognizer.decode_stream(stream, context=context, language=language, source=source)
    segment = stream.result
    if (
        source == 'file' and EngineCapabilities.TIMESTAMPS not in recognizer.capabilities
        and aligner and segment.text.strip()
    ):
        logger.debug("正在对文件分片执行对齐补齐")
        alignment = aligner.align(audio=samples, text=segment.text, language=language, offset_sec=0.0)
        if alignment and alignment.items:
            segment.tokens = [item.text for item in alignment.items]
            segment.timestamps = [item.start_time for item in alignment.items]
    return segment


class TaskPipeline:
    """
    语音识别处理流水线
    
    统筹核心 ASR 引擎、标点模型和对齐器插件的协作。
    基于任务源（mic/file）和引擎能力（Capabilities）自适应调整流水线深度。
    """

    def __init__(self, recognizer, punc_model=None, aligner=None, state: WorkerState = None):
        self.recognizer = recognizer
        self.punc_model = punc_model
        self.aligner = aligner
        self.formatter = TextFormatter(punc_model)
        self.state = state or WorkerState()

    def _process_simple_merge(self, result: Result, stream_result_text: str) -> None:
        """ 处理简单文本拼接（主要输出，用于语音输入） """
        try:
            segment_text = stream_result_text.replace('@@', '').strip()
            segment_text = re.sub(r'\s+', ' ', segment_text)
            
            prev_len = len(result.text)
            result.text = merge_by_text(result.text, segment_text)
            added_chars = len(result.text) - prev_len
            
            logger.debug(f"简单拼接: +{added_chars} 字符, 片段={len(segment_text)}, 总={len(result.text)}")
        except Exception as e:
            logger.warning(f"简单文本拼接失败: {e}")

    def process(self, task: Task) -> Result:
        """Process one task under its prompt/transcript logging policy."""
        with transcript_logging(getattr(task, "log_transcript", True)):
            return self._process(task)

    def process_native(self, task: Task, cancelled) -> Result:
        """Let the resident CrispASR model process one whole file."""
        transcribe = getattr(self.recognizer, "transcribe_native", None)
        if transcribe is None:
            raise RuntimeError("The loaded recognition engine does not support native transcription")
        payload = transcribe(
            task.native, context=task.context, language=task.language, cancelled=cancelled,
            deadline_monotonic=task.deadline_monotonic,
        )
        return Result(
            task_id=task.task_id, socket_id=task.socket_id, type=task.type,
            time_start=task.time_start, time_submit=task.time_submit, time_complete=time.time(),
            is_final=True, text=payload["text"] if isinstance(payload, dict) else payload,
            native_payload=payload,
        )

    def _process(self, task: Task) -> Result:
        """处理音频片段，并在终止消息到达时完成会话。"""
        try:
            logger.info(f"任务 {task.task_id[:8]}, 语言={task.language}, 类型={task.type}")
            session = self.state.get_session(task.task_id, task.socket_id, task.type)
            if getattr(task, "replace_preview", False):
                # Keep queued preview objects intact while replacing all partial text and timings.
                session.result = Result(task.task_id, task.socket_id, task.type)
            result = session.result
            samples = process_audio_task(task, result)

            if samples is not None:
                self._recognize_segment(task, session, samples)
            if task.is_final:
                self._finalize(result)

            result.time_start = task.time_start
            result.time_submit = task.time_submit
            result.time_complete = time.time()
            result.is_final = task.is_final
            if result.is_final:
                logger.info(
                    f"任务完成: {task.task_id[:8]}, 时长={result.duration:.2f}s, "
                    f"最终片段耗时={result.time_complete - task.time_submit:.3f}s"
                )
            return result

        except Exception as e:
            if transcript_logging_enabled():
                logger.error(f"推理管线错误: {e}", exc_info=True)
            else:
                logger.error("推理管线错误: [details redacted]", exc_info=False)
            raise

    def _recognize_segment(self, task: Task, session: RecognitionSession, samples) -> None:
        result = session.result
        segment = decode_segment(
            self.recognizer, self.aligner, samples,
            sample_rate=task.samplerate, source=task.type, context=task.context, language=task.language,
        )
        if transcript_logging_enabled():
            logger.info(f'模型输出：{segment.text}')
            console.print(f'\033[0G  模型输出：[cyan]{segment.text}', soft_wrap=True)
        else:
            logger.info(f'模型输出：[redacted], 字符数={len(segment.text)}')
            console.print('\033[0G  模型输出：[dim]<redacted>', soft_wrap=True)
        self._process_simple_merge(result, segment.text)

        # Both the local adapter and the split inferencer return empty tokens
        # when a successful Cohere decode has no complete word alignment.
        estimated = False
        if task.type == "file" and not segment.tokens and segment.text.strip() and (
            getattr(self.recognizer, "cohere", False)
            or (isinstance(self.recognizer, InferenceClient) and ServerConfig.model_type in COHERE_MODELS)
        ):
            segment.tokens, segment.timestamps = estimated_timings(segment.text, len(samples) / task.samplerate)
            estimated = True
        estimated_boundary = estimated or getattr(session, "estimated_tail", False)
        if segment.tokens:
            session.estimated_tail = estimated

        # Token 拼接器会在尚无历史 token 时直接采用本片段。
        result.tokens, result.timestamps = merge_tokens_by_sequence_matcher(
            prev_tokens=result.tokens,
            prev_timestamps=result.timestamps,
            new_tokens=process_tokens_safely(segment.tokens),
            new_timestamps=list(segment.timestamps),
            offset=task.offset,
            overlap=task.overlap,
            estimated_boundary=estimated_boundary,
        )
        result.text_accu = tokens_to_text(result.tokens)

    def _finalize(self, result: Result) -> None:
        raw_text = result.text
        result.text = self.formatter.format(raw_text)
        if result.text_accu == raw_text:
            result.text_accu = result.text
        else:
            result.text_accu = self.formatter.format(result.text_accu)

        if transcript_logging_enabled():
            console.print(f'  片段拼接：[purple]{raw_text}', soft_wrap=True)
            console.print(f'  格式化后：[green]{result.text}\n', soft_wrap=True)
            logger.debug(f'格式调整：{raw_text} --> {result.text}')
        else:
            console.print('  片段拼接：[dim]<redacted>', soft_wrap=True)
            console.print('  格式化后：[dim]<redacted>\n', soft_wrap=True)
            logger.debug(
                f'格式调整：[redacted], '
                f'原字符数={len(raw_text)}, 格式化字符数={len(result.text)}'
            )

        if result.tokens and result.text_accu:
            result.tokens, result.timestamps = sync_tokens_from_text(
                result.tokens, result.timestamps, result.text_accu
            )

        if not result.tokens and result.text:
            result.text_accu = result.text
            chars = list(result.text_accu.replace(' ', ''))
            if chars and result.duration > 0:
                seconds_per_char = result.duration / len(chars)
                result.tokens = chars
                result.timestamps = [i * seconds_per_char for i in range(len(chars))]
