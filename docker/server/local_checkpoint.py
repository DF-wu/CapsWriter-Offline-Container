"""Preserve the operator's local GGUF across changes to the active weights."""

import os
import shutil
from contextlib import ExitStack, contextmanager
from pathlib import Path

from docker.server.asset_files import (
    _open_directory_nofollow,
    _open_regular_file_at,
    _stable_stat_signature,
    mount_table,
)
from docker.server.model_volume import require_model_volume_path
from fork_server.qwen_override import LOCAL_MODEL_PATH

_IMPORTED = Path("model-imports") / LOCAL_MODEL_PATH.name
_LEGACY = LOCAL_MODEL_PATH.parent.with_name(".Qwen3-ASR.capswriter-backup") / LOCAL_MODEL_PATH.name
_PARTIAL = ".capswriter-custom.gguf.partial"
_BLOCK = 1024 * 1024


def _imports_are_persistent() -> bool:
    target = _IMPORTED.parent.absolute()
    return any(path == target and fs not in {b"tmpfs", b"ramfs"} for path, fs in mount_table())


def local_checkpoint_source() -> Path:
    """Called under the bootstrap lock after legacy directory recovery."""
    if os.path.lexists(LOCAL_MODEL_PATH):
        return LOCAL_MODEL_PATH
    return _IMPORTED


def local_checkpoint_needs_reconciliation(selected_local: bool) -> bool:
    if os.path.lexists(_LEGACY) or os.path.lexists(LOCAL_MODEL_PATH.with_name(_PARTIAL)):
        return True
    if selected_local:
        return not os.path.lexists(LOCAL_MODEL_PATH)
    return os.path.lexists(LOCAL_MODEL_PATH)


@contextmanager
def _directory(path: Path, *, create: bool = False):
    descriptor = _open_directory_nofollow(path, create=create)
    try:
        yield descriptor
    finally:
        os.close(descriptor)


def _discard_partial(directory: int) -> None:
    try:
        os.unlink(_PARTIAL, dir_fd=directory)
    except FileNotFoundError:
        pass


def _ensure_unchanged(root: int, name: str, signature: tuple[int, ...]) -> None:
    current = os.stat(name, dir_fd=root, follow_symlinks=False)
    if _stable_stat_signature(current) != signature:
        raise ValueError(f"{name} changed during checkpoint transfer; restart to retry")


def _publish_copy(source_file, src_dir: int, signature: tuple[int, ...],
                  target_fd: int, filename: str) -> None:
    _discard_partial(target_fd)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW
    fd = os.open(_PARTIAL, flags, 0o600, dir_fd=target_fd)
    try:
        with os.fdopen(fd, "wb") as output:
            shutil.copyfileobj(source_file, output, length=_BLOCK)
            output.flush()
            os.fsync(output.fileno())
        _ensure_unchanged(src_dir, filename, signature)
        # link publishes a complete file without overwriting another copy.
        os.link(_PARTIAL, filename, src_dir_fd=target_fd, dst_dir_fd=target_fd,
                follow_symlinks=False)
    finally:
        _discard_partial(target_fd)


def _transfer(source: Path, target: Path, *, retire_source: bool) -> None:
    import fcntl

    require_model_volume_path(target)
    if retire_source:
        require_model_volume_path(source)
    with ExitStack() as stack:
        src_dir = stack.enter_context(_directory(source.parent))
        dst_dir = stack.enter_context(_directory(target.parent, create=target == LOCAL_MODEL_PATH))
        if os.path.samestat(os.fstat(src_dir), os.fstat(dst_dir)):
            raise ValueError(f"{source} and {target} must reside in separate directories")
        # Two independent model volumes may use the same imports volume.
        fcntl.flock(dst_dir, fcntl.LOCK_EX)
        fd = _open_regular_file_at(src_dir, Path(source.name))
        src = stack.enter_context(os.fdopen(fd, "rb"))
        signature = _stable_stat_signature(os.fstat(fd))
        try:
            dst = _open_regular_file_at(dst_dir, Path(target.name))
        except FileNotFoundError:
            _publish_copy(src, src_dir, signature, dst_dir, target.name)
        else:
            with os.fdopen(dst, "rb") as saved:
                saved_signature = _stable_stat_signature(os.fstat(dst))
                while True:
                    chunk = src.read(_BLOCK)
                    if chunk != saved.read(_BLOCK):
                        raise ValueError(f"Different checkpoints at {source} and {target}. "
                                         "Move one to a separate backup and restart.")
                    if not chunk:
                        break
                if retire_source:
                    os.fsync(dst)
                _ensure_unchanged(dst_dir, target.name, saved_signature)
            _discard_partial(dst_dir)
        os.fsync(dst_dir)
        _ensure_unchanged(src_dir, source.name, signature)
        if retire_source:
            os.unlink(source.name, dir_fd=src_dir)
            os.fsync(src_dir)


def reconcile_local_checkpoint(selected_local: bool) -> None:
    """Call under the model bootstrap lock, after recovering legacy directories."""
    partial = LOCAL_MODEL_PATH.with_name(_PARTIAL)
    if os.path.lexists(partial):
        require_model_volume_path(partial)
        with _directory(partial.parent) as parent:
            _discard_partial(parent)
    if selected_local:
        if os.path.lexists(_LEGACY):
            _transfer(_LEGACY, LOCAL_MODEL_PATH, retire_source=True)
        if not os.path.lexists(LOCAL_MODEL_PATH):
            _transfer(_IMPORTED, LOCAL_MODEL_PATH, retire_source=False)
        return

    for path in (LOCAL_MODEL_PATH, _LEGACY):
        if not os.path.lexists(path):
            continue
        if not _imports_are_persistent():
            raise ValueError(f"Mount a persistent volume at {_IMPORTED.parent.absolute()} "
                             f"or move {path} out of the model volume before switching.")
        _transfer(path, _IMPORTED, retire_source=True)
        print(f"Saved local checkpoint from {path} to {_IMPORTED}")
