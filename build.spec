# -*- mode: python ; coding: utf-8 -*-
"""
现代化 PyInstaller 打包配置
适配 PyInstaller 6.0+ 版本
"""

from importlib.util import find_spec
import json
import os
from os.path import basename
from pathlib import Path
from platform import system
from shutil import copy2, copytree
import sys

from PyInstaller.utils.hooks import collect_all, collect_submodules

# ==================== 打包配置选项 ====================

# 是否收集 CUDA provider
# - True: 包含 onnxruntime_providers_cuda.dll，支持 GPU 加速（需要在用户机器安装 CUDA 和 CUDNN）
# - False: 不包含 CUDA provider，只使用 CPU 模式（打包体积更小，兼容性更好）
INCLUDE_CUDA_PROVIDER = False

# 打包变体（环境变量 CAPSWRITER_BUILD_VARIANT）
# - full  : 服务端 + 客户端（默认，dist/CapsWriter-Offline）
# - client: 仅客户端，连接远端/容器 Server（dist/CapsWriter-Offline-Client）
BUILD_VARIANT = os.environ.get('CAPSWRITER_BUILD_VARIANT', 'full').strip().lower() or 'full'

# ====================================================

if BUILD_VARIANT not in ('full', 'client'):
    raise RuntimeError(
        f'CAPSWRITER_BUILD_VARIANT must be full or client, not {BUILD_VARIANT!r}'
    )
INCLUDE_SERVER = BUILD_VARIANT == 'full'
DIST_NAME = 'CapsWriter-Offline' if INCLUDE_SERVER else 'CapsWriter-Offline-Client'

if system() != 'Windows':
    raise RuntimeError('build.spec supports only Windows production artifacts')
if sys.version_info[:2] != (3, 12):
    raise RuntimeError('build.spec production artifacts require CPython 3.12')
if sys.maxsize <= 2**32:
    raise RuntimeError('build.spec production artifacts require 64-bit Python')


# 初始化空列表
binaries = []
datas = []
# 客户端（及共用）运行时；服务端在此基础上追加推理依赖。
hiddenimports = [
    'artifact_self_check',
    'user_config',
    'websockets',
    'websockets.client',
    'websockets.server',
    'rich',
    'rich.console',
    'rich.markdown',
    'rich._unicode_data.unicode17-0-0',
    'keyboard',
    'pynput',
    'pyclip',
    'numpy',
    'sounddevice',
    'pypinyin',
    'rapidfuzz',
    'watchdog',
    'typer',
    'colorama',
    'srt',
    'PIL',
    'PIL.Image',
    'pystray',
    'openai',
    'ollama',
    'httpx',
    'markdown',
    'tkhtmlview',
]
# 仅服务端推理需要；客户端从不 import，client 变体也会显式排除。
server_only_hiddenimports = [
    'numba',
    'soundfile',
    'sherpa_onnx',
    'sentencepiece',
    'onnxruntime',
    'gguf',
]
server_only_packages = (
    'numba', 'llvmlite', 'soundfile', 'sherpa_onnx', 'sentencepiece',
    'onnxruntime', 'gguf', 'fork_server', 'fastapi', 'starlette', 'uvicorn',
    'multipart', 'python_multipart',
)


def require_importable(package, import_name=None):
    selected_name = import_name or package
    try:
        available = find_spec(selected_name) is not None
    except (ImportError, ModuleNotFoundError, AttributeError) as error:
        raise RuntimeError(
            f'Cannot inspect Windows build dependency {package} ({selected_name})'
        ) from error
    if not available:
        raise RuntimeError(
            f'Missing Windows build dependency {package} (import {selected_name})'
        )


def without_cuda_provider(entries):
    filtered = []
    for src, dest in entries:
        if 'providers_cuda' in basename(src).lower():
            print(f'[INFO] Excluding CUDA provider: {ascii(basename(src))}')
            continue
        filtered.append((src, dest))
    return filtered

# Sherpa/Pillow carry native/data files that static analysis cannot infer.
# These are production requirements: a missing package or failed collection
# must stop the build instead of producing a subtly incomplete artifact.
# 客户端只需要 Pillow（托盘图标）；Sherpa/SentencePiece 只交给服务端 Analysis。
require_importable('Pillow', 'PIL')
pillow_datas, pillow_binaries, pillow_hiddenimports = collect_all('PIL')
datas += pillow_datas
binaries += pillow_binaries
hiddenimports += pillow_hiddenimports

server_binaries = list(binaries)
server_datas = list(datas)
server_hiddenimports = list(hiddenimports) + server_only_hiddenimports
if INCLUDE_SERVER:
    require_importable('sherpa-onnx', 'sherpa_onnx')
    sherpa_datas, sherpa_binaries, sherpa_hiddenimports = collect_all('sherpa_onnx')
    if not INCLUDE_CUDA_PROVIDER:
        sherpa_datas = without_cuda_provider(sherpa_datas)
        sherpa_binaries = without_cuda_provider(sherpa_binaries)
    server_datas += sherpa_datas
    server_binaries += sherpa_binaries
    server_hiddenimports += sherpa_hiddenimports

    require_importable('sentencepiece')
    sentencepiece_datas, sentencepiece_binaries, sentencepiece_hiddenimports = collect_all(
        'sentencepiece'
    )
    server_datas += sentencepiece_datas
    server_binaries += sentencepiece_binaries
    server_hiddenimports += sentencepiece_hiddenimports

# The settings window is loaded on demand from the tray or --settings.
# Collect it explicitly so the frozen client can open it before ASR startup.
require_importable('fork_client')
hiddenimports += collect_submodules('fork_client')
hiddenimports += ['tkinter', 'tkinter.ttk', 'tkinter.messagebox']
server_hiddenimports += collect_submodules('fork_client')
server_hiddenimports += ['tkinter', 'tkinter.ttk', 'tkinter.messagebox']

# Fork server runtime. The Windows distribution uses the universal entrypoint:
# it selects the exact upstream server lifecycle by default and the fork server
# only when the optional OpenAI-compatible API is enabled. Collect the complete
# plugin-driven package trees because FastAPI/Pydantic/Uvicorn contain dynamic
# imports that static analysis does not reliably discover across supported
# Python versions.
server_packages = (
    'fork_server',
    'fastapi',
    'starlette',
    'uvicorn',
    'pydantic',
    'pydantic_core',
    'multipart',
    'python_multipart',
)
for package in server_packages if INCLUDE_SERVER else ():
    require_importable(package)
    try:
        if package == 'fork_server':
            package_modules = collect_submodules(
                package,
                filter=lambda name: '.tests' not in name,
            )
        else:
            package_modules = collect_submodules(package)
    except Exception as error:
        raise RuntimeError(f'Cannot collect HTTP API package {package}') from error
    server_hiddenimports += package_modules

# # 对所有模块用 .py 源码而非 .pyc（猴子补丁 _get_module_collection_mode）
# import PyInstaller.building.build_main as _bm
# _bm._get_module_collection_mode = lambda md, n, na=False: _bm._ModuleCollectionMode.PY

if INCLUDE_SERVER:
    a_1 = Analysis(
        ['start_server_universal.py'],
        pathex=[],
        binaries=server_binaries,
        datas=server_datas,
        hiddenimports=server_hiddenimports,
        hookspath=[],
        hooksconfig={},
        runtime_hooks=['build_hook.py'],
        excludes=['IPython',
                  'PySide6', 'PySide2', 'PyQt5',
                  'matplotlib', 'wx',
                  'funasr', 'torch',
                  ],
        noarchive=True,
    )

    # 过滤掉从二进制依赖分析中收集的 DLL
    # 这些 DLL 是 PyInstaller 在分析 DLL 依赖时自动收集的
    # 我们排除从系统 CUDA 安装目录收集的 DLL（它们应该运行时从系统加载）
    filtered_binaries = []
    for name, src, type in a_1.binaries:
        src_lower = src.lower() if isinstance(src, str) else ''
        is_system_cuda_dll = (
            '\\nvidia gpu computing toolkit\\cuda\\' in src_lower or
            '\\nvidia\\cudnn\\' in src_lower or
            ('\\cuda\\v' in src_lower and '\\bin\\' in src_lower)
        )
        is_unwanted_onnx_dll = (
            'onnxruntime_providers_cuda.dll' in name.lower() 
        )

        if not is_system_cuda_dll and not is_unwanted_onnx_dll:
            filtered_binaries.append((name, src, type))
        else:
            reason = "system CUDA DLL" if is_system_cuda_dll else "redundant ONNX DLL"
            print(
                f"[INFO] Excluding {reason}: {ascii(name)} "
                f"(collected from {ascii(src)})"
            )
    a_1.binaries = filtered_binaries

a_2 = Analysis(
    ['start_client.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=['build_hook.py'],
    excludes=['IPython',
              'PySide6', 'PySide2', 'PyQt5',
              'matplotlib', 'wx',
              'funasr', 'torch',
              *server_only_packages,
              ],
    noarchive=True,
)

# 客户端也过滤从系统 CUDA 目录收集的 DLL（保持一致性）
filtered_binaries = []
for name, src, type in a_2.binaries:
    src_lower = src.lower() if isinstance(src, str) else ''
    is_system_cuda_dll = (
        '\\nvidia gpu computing toolkit\\cuda\\' in src_lower or
        '\\nvidia\\cudnn\\' in src_lower or
        ('\\cuda\\v' in src_lower and '\\bin\\' in src_lower)
    )
    is_unwanted_onnx_dll = (
        'onnxruntime_providers_cuda.dll' in name.lower() or
        'directml.dll' in name.lower()
    )

    if not is_system_cuda_dll and not is_unwanted_onnx_dll:
        filtered_binaries.append((name, src, type))
    else:
        reason = "system CUDA DLL" if is_system_cuda_dll else "redundant ONNX DLL"
        print(
            f"[INFO] Excluding {reason}: {ascii(name)} "
            f"(collected from {ascii(src)})"
        )
a_2.binaries = filtered_binaries


# 排除不要打包的模块（这些将作为源文件复制）
private_module = ['core', 'config_client', 'config_server', 'LLM', ]

analyses = (a_1, a_2) if INCLUDE_SERVER else (a_2,)

for which in analyses:
    filtered = []
    for name, src, type in which.pure:
        if not any(name == m or name.startswith(m + '.') for m in private_module):
            filtered.append((name, src, type))
    which.pure = filtered

# noarchive 会将私有模块也编译成 .pyc 放进 datas，排除掉以保持源码运行
for which in analyses:
    filtered = []
    for name, src, type in which.datas:
        is_private = any(
            name.startswith(m + '/') or name.startswith(m + '\\') or name in (m + '.py', m + '.pyc')
            for m in private_module
        )
        if not is_private:
            filtered.append((name, src, type))
    which.datas = filtered


pyz_2 = PYZ(a_2.pure)

collected = []
if INCLUDE_SERVER:
    pyz_1 = PYZ(a_1.pure)
    exe_1 = EXE(
        pyz_1,
        a_1.scripts,
        [],
        exclude_binaries=True,
        name='start_server',
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=True,
        console=True,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=['assets\\\\icon.ico'],
        # 所有第三方依赖放入 internal 目录
        contents_directory='internal',
    )
    collected += [exe_1, a_1.binaries, a_1.datas]

exe_2 = EXE(
    pyz_2,
    a_2.scripts,
    [],
    exclude_binaries=True,
    name='start_client',
    version=str(Path(SPECPATH) / 'assets' / 'windows-client-version.txt'),
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['assets\\\\icon.ico'],
    # 所有第三方依赖放入 internal 目录
    contents_directory='internal',
)

collected += [exe_2, a_2.binaries, a_2.datas]

coll = COLLECT(
    *collected,
    strip=False,
    upx=True,
    upx_exclude=[],
    name=DIST_NAME,
)


# Assemble a genuinely portable distribution.  Immutable product trees are
# copied into dist; mutable/model data starts empty.  Never follow source-tree
# symlinks or junctions and never smuggle local caches, secrets, archives, model
# blobs, logs, or non-Windows native libraries into a release.
source_root = Path(SPECPATH).resolve()
dest_root = Path(DISTPATH) / basename(coll.name)
required_files = (
    'config_client.py',
    'hot.txt',
    'hot-rule.txt',
    'readme.md',
    'README.zh-TW.md',
    'LICENSE',
)
required_folders = ('core', 'LLM', 'assets', 'docs')
mutable_folders = ('logs',)
if INCLUDE_SERVER:
    required_files += ('config_server.py', 'hot-server.txt')
    mutable_folders += ('models',)
    console_dist = source_root / 'client/web/dist'
    if not (console_dist / 'index.html').is_file():
        raise RuntimeError('Build the Web console with npm ci and npm run build in client/web first')

ignored_directory_names = {
    '__pycache__',
    '.ipynb_checkpoints',
    '.pytest_cache',
    '.mypy_cache',
    '.ruff_cache',
    '.git',
    'node_modules',
    'log',
    'logs',
    'models',
}
ignored_suffixes = (
    '.pyc', '.pyo', '.bak', '.orig', '.log',
    '.zip', '.7z', '.rar', '.tar', '.tar.gz', '.tgz', '.gz', '.bz2', '.xz',
    '.whl',
    '.onnx', '.ort', '.tflite', '.gguf', '.bin', '.model', '.engine',
    '.ckpt', '.pt', '.pth', '.safetensors',
    '.key', '.pem', '.p12', '.pfx',
)


def is_link_or_junction(path):
    candidate = Path(path)
    if candidate.is_symlink():
        return True
    is_junction = getattr(candidate, 'is_junction', None)
    return bool(is_junction and is_junction())


def portable_copy_ignore(directory, names):
    ignored = []
    for name in names:
        candidate = Path(directory) / name
        lower_name = name.lower()
        if (
            # 仅客户端包不携带服务端源码与推理引擎。
            (not INCLUDE_SERVER and candidate.resolve() == source_root / 'core' / 'server')
            or lower_name in ignored_directory_names
            or lower_name.startswith('.env')
            or lower_name.endswith(ignored_suffixes)
            or '.so.' in lower_name
            or lower_name.endswith(('.so', '.dylib'))
            or is_link_or_junction(candidate)
        ):
            ignored.append(name)
    return ignored


if INCLUDE_SERVER:
    copytree(console_dist, dest_root / 'client/web/dist', ignore=portable_copy_ignore, dirs_exist_ok=True)


for relative in required_files:
    source = source_root / relative
    if not source.is_file() or is_link_or_junction(source):
        raise RuntimeError(f'Missing required Windows artifact file: {relative}')
    copy2(source, dest_root / relative)

for relative in required_folders:
    source = source_root / relative
    if not source.is_dir() or is_link_or_junction(source):
        raise RuntimeError(f'Missing required Windows artifact directory: {relative}')
    copytree(
        source,
        dest_root / relative,
        copy_function=copy2,
        dirs_exist_ok=True,
        ignore=portable_copy_ignore,
    )

for relative in mutable_folders:
    destination = dest_root / relative
    if destination.exists():
        if not destination.is_dir() or is_link_or_junction(destination):
            raise RuntimeError(f'Windows artifact mutable path is not a real directory: {relative}')
        if any(destination.iterdir()):
            raise RuntimeError(f'Windows artifact mutable path must be empty: {relative}')
    else:
        destination.mkdir()

# 记录打包变体，供 --artifact-self-check 选择对应的目录契约。
(dest_root / 'internal' / 'capswriter-package.json').write_text(
    json.dumps({'variant': BUILD_VARIANT}, sort_keys=True) + '\n',
    encoding='utf-8',
)
