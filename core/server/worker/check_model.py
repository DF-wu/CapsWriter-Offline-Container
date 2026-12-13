# coding: utf-8
"""
模型检查模块

检查配置的语音模型文件是否存在，如果不存在则提供下载链接。
"""

import sys
from config_server import ServerConfig as Config
from config_server import ModelPaths, ModelDownloadLinks
from core.server.state import console
from core.tools.interactive import pause_on_error
from fork_server.inference_client import InferenceClient
from fork_server.model_policy import require_supported_model
from fork_server.qwen_override import crisp_runtime_path, configured_qwen_override
from . import logger



def check_model() -> None:
    """
    根据配置的模型类型检查所需的模型文件是否存在
    
    如果模型文件不存在，显示错误信息和下载链接后退出程序。
    
    Raises:
        SystemExit: 当模型类型不支持或模型文件缺失时退出
    """
    try:
        if InferenceClient.configured() is not None:
            return
        model_type = require_supported_model(Config.model_type, "ServerConfig.model_type")
        override = configured_qwen_override() if model_type == "qwen_asr" else None
    except ValueError as error:
        logger.error(str(error))
        pause_on_error('按回车退出')
        sys.exit(1)
    logger.debug(f"检查模型文件, 类型: {model_type}")

    if override is not None:
        if not override.model_path.is_file() or not crisp_runtime_path().is_file():
            logger.error("Qwen GGUF override requires model %s and runtime %s.", override.model_path, crisp_runtime_path())
            sys.exit(1)
        return

    # 根据模型类型确定需要检查的文件
    if model_type == 'fun_asr_nano':
        model_dir = ModelPaths.fun_asr_nano_gguf_dir
        required_files = [
            ModelPaths.fun_asr_nano_gguf_encoder_adaptor,
            ModelPaths.fun_asr_nano_gguf_ctc,
            ModelPaths.fun_asr_nano_gguf_llm_decode,
            ModelPaths.fun_asr_nano_gguf_token,
        ]
    else:
        model_dir = ModelPaths.qwen3_asr_gguf_dir
        required_files = [
            ModelPaths.qwen3_asr_gguf_encoder_frontend,
            ModelPaths.qwen3_asr_gguf_encoder_backend,
            ModelPaths.qwen3_asr_gguf_llm_decode,
        ]
    # 检查所有必需的文件
    missing_files = []
    for file_path in required_files:
        if not file_path.exists():
            missing_files.append(file_path)
            logger.warning(f"模型文件缺失: [bold yellow]{file_path}[/bold yellow]")

    # 如果有缺失的文件，显示错误信息并提供下载链接
    if missing_files:
        logger.error(f"模型文件检查失败，共 {len(missing_files)} 个文件缺失")
        error_msg = f'\n[bold red]未能找到模型文件[/bold red]\n\n'
        error_msg += f'当前配置的模型类型：[bold yellow]{model_type}[/bold yellow]\n\n'
        for file_path in missing_files:
            error_msg += f'未找到：[bold yellow]{file_path.name}[/bold yellow]\n'

        # 检查是否有文件被错放到上级目录
        for parent in model_dir.parents:
            if any((parent / fp.name).exists() for fp in missing_files):
                error_msg += f'\n模型文件似乎错放到了上级目录，请确保放到：[bold yellow]{model_dir}[/bold yellow]\n'
                break

        # 提供统一下载页面链接
        error_msg += f'\n模型发布页面：\n'
        error_msg += f'[cyan]{ModelDownloadLinks.models_page}[/cyan]\n\n'

        error_msg += f'请根据发布页说明，将模型解压到 [cyan]{ModelPaths.model_dir}[/cyan] 下的正确目录\n'
        error_msg += '\n'
        
        logger.error(error_msg)
        pause_on_error('按回车退出')
        sys.exit(1)

    # 所有必需文件检查通过
    logger.info(f"模型文件检查通过 ({model_type})")
    console.print(f'[green4]模型文件检查通过 ({model_type})', end='\n\n')
