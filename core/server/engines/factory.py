# coding: utf-8
import os

from .base import BaseASREngine, BasePuncEngine, BaseAlignEngine
from config_server import (
    FunASRNanoGGUFArgs, Qwen3ASRGGUFArgs,
    ModelPaths, ForceAlignerGGUFArgs
)
from fork_server.cohere import cohere_options
from fork_server.model_policy import require_supported_model
from fork_server.native_macos import vulkan_options
from fork_server.qwen_override import (
    configured_full_gguf, full_gguf_backend, full_gguf_decode_options,
)


class EngineFactory:
    """
    引擎工厂类
    
    统一管理所有识别引擎、标点引擎和对齐引擎的实例化逻辑。
    使用延迟加载模式避免启动过慢。
    """

    # --- ASR 引擎加载器 ---

    @staticmethod
    def _load_fun_asr_nano():
        from .fun_asr_gguf.asr_engine import FunASREngine, ASREngineConfig as FunASRConfig
        return FunASREngine, FunASRConfig, FunASRNanoGGUFArgs

    @staticmethod
    def _load_qwen_asr():
        from .qwen_asr_gguf.asr_engine import QwenASREngine, ASREngineConfig as QwenASRConfig
        return QwenASREngine, QwenASRConfig, Qwen3ASRGGUFArgs

    _ASR_LOADERS = {
        'qwen_asr': _load_qwen_asr,
        'fun_asr_nano': _load_fun_asr_nano,
    }

    @staticmethod
    def create_asr_engine(model_type: str, *, eager=True) -> BaseASREngine:
        """创建 ASR 核心引擎"""
        model_type = require_supported_model(model_type, "ServerConfig.model_type")
        override = configured_full_gguf(model_type)
        if override is not None:
            from .qwen_full_gguf import CrispASREngine

            backend = full_gguf_backend(cohere=override.cohere)
            return CrispASREngine(
                override.model_path, override.runtime_path, backend=backend, eager=eager,
                cohere=override.cohere,
                **(vulkan_options() if backend == "vulkan" else {}),
                **(cohere_options(os.environ) if override.cohere else full_gguf_decode_options()),
            )
        loader = EngineFactory._ASR_LOADERS[model_type]
        EngineClass, ConfigClass, ArgsObj = loader()
        
        config_data = {k: v for k, v in ArgsObj.__dict__.items() if not k.startswith('_')}
        config = ConfigClass(**config_data)
        
        return EngineClass(config)

    # --- 辅助引擎加载器 ---

    @staticmethod
    def create_punc_engine() -> BasePuncEngine:
        """创建标点引擎 (目前使用 CT-Transformer)"""
        try:
            from .ct_transformer.punc_engine import CTTransformerPuncEngine
            model_path = ModelPaths.punc_model_dir.as_posix()
            return CTTransformerPuncEngine(model_path)
        except Exception as e:
            from . import logger
            logger.warning(f"⚠️ [警告] 标点模型加载失败 (原因: {e})，系统将以【无标点模式】继续运行...")
            return BasePuncEngine(None)

    @staticmethod
    def create_align_engine() -> BaseAlignEngine:
        """创建对齐引擎 (目前使用 Qwen Force Aligner)"""
        try:
            from .force_aligner_gguf.align_engine import QwenForceAligner, AlignerConfig
            align_cfg_data = {
                k: v for k, v in ForceAlignerGGUFArgs.__dict__.items() 
                if not k.startswith('_')
            }
            config = AlignerConfig(**align_cfg_data)
            return QwenForceAligner(config)
        except Exception as e:
            from . import logger
            msg = f"⚠️ [警告] 对齐模型加载失败，原因: \n\n{e}\n\n系统将以【无精确时间戳模式】继续运行...\n\n"
            # 检查模型文件是否错放到上级目录
            aligner_dir = ModelPaths.force_aligner_gguf_dir
            aligner_files = [
                ModelPaths.force_aligner_gguf_encoder_frontend,
                ModelPaths.force_aligner_gguf_encoder_backend,
                ModelPaths.force_aligner_gguf_llm_decode,
            ]
            for parent in aligner_dir.parents:
                if any((parent / fp.name).exists() for fp in aligner_files):
                    msg += f"模型文件似乎错放到了上级目录，应解压到：[bold yellow]{aligner_dir}[/bold yellow]\n\n"
                    break
            logger.warning(msg)
            return BaseAlignEngine(None)
