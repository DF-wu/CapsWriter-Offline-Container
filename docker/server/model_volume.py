"""Inventory the installer-owned ASR checkpoints on a server model volume."""

from collections.abc import Iterable, Iterator
import os
from pathlib import Path
import re
import stat

from docker.server.asset_files import _open_directory_nofollow, _secure_open_flags, mount_table
from fork_server.qwen_override import CACHE_ROOT, LOCAL_MODEL_PATH, MODEL_FILENAME


_MODELS = LOCAL_MODEL_PATH.parent.parent
_DOWNLOADS = _MODELS / ".downloads"
_READY_MARKER = ".capswriter-model-ready.json"
# The pre-V3 downloader declared these files in its config_server.ModelPaths.
_RETIRED_CHECKPOINTS = {
    _MODELS / "SenseVoice-Small" / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17":
        ("model.onnx", "tokens.txt"),
    _MODELS / "Paraformer" / "speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx":
        ("model.onnx", "tokens.txt"),
}
_CACHE_ID = re.compile(r"[0-9a-f]{64}")
_CACHE_BACKUP = re.compile(r"\.([0-9a-f]{64})\.capswriter-backup")


def _entries(parent: Path) -> list[str]:
    try:
        descriptor = _open_directory_nofollow(parent)
    except FileNotFoundError:
        return []
    try:
        return os.listdir(descriptor)
    finally:
        os.close(descriptor)


def _existing(path: Path) -> Iterator[Path]:
    if path.name in _entries(path.parent):
        yield path


def _staging_for(target: Path) -> Iterator[Path]:
    prefix = f".{target.name}.capswriter-staging-"
    for name in _entries(target.parent):
        if name.startswith(prefix):
            yield target.parent / name


def _checkpoint_paths(root: Path, members: Iterable[Path | str]) -> Iterator[Path]:
    # Preserve files the installer did not place inside the checkpoint. Leftover
    # directories and operator files do not require reconciliation on a warm start.
    if root.is_symlink():
        yield root
        return
    present = set(_entries(root))
    for member in members:
        path = Path(member)
        if path.parts[0] not in present:
            continue
        candidate = root / path
        try:
            kind = candidate.lstat().st_mode
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(kind):
            yield candidate


def official_checkpoint_paths(asset, root: Path | None = None) -> Iterator[Path]:
    """Shipped files and the installation marker, including in older backups."""
    root = asset.target_dir if root is None else root
    yield from _checkpoint_paths(root, [*asset.required_relative_paths(), _READY_MARKER])


def override_checkpoint_paths(root: Path) -> Iterator[Path]:
    yield from _checkpoint_paths(root, (
        MODEL_FILENAME, MODEL_FILENAME + ".part", ".capswriter-qwen-override.json",
    ))


def _legacy_family_paths(asset) -> Iterator[Path]:
    # Old installers promoted the entire family directory. It could contain
    # operator files, so remove just the old checkpoint and marker from backups.
    target = asset.target_dir
    family = target.parent
    yield from _staging_for(family)
    backup = family.with_name(f".{family.name}.capswriter-backup")
    yield from official_checkpoint_paths(asset, backup / target.name)
    yield from _existing(backup / _READY_MARKER)
    yield from _existing(family / _READY_MARKER)


def stale_model_paths(
    assets_by_type, selected_assets, selected_override, *, keep_selected_archives: bool,
) -> Iterator[Path]:
    """Find managed weight files that do not belong to the requested selection.

    Under the lock, selected archives and checkpoint backups may recover an
    interrupted install. A completed install needs neither.
    """
    for assets in assets_by_type.values():
        for asset in assets:
            selected = asset in selected_assets
            target = Path(asset.target_dir)
            if not selected:
                yield from official_checkpoint_paths(asset)
            yield from _staging_for(target)
            archive = Path(asset.archive_path)
            if not (selected and keep_selected_archives):
                yield from official_checkpoint_paths(asset, target.with_name(f".{target.name}.capswriter-backup"))
                yield from _existing(archive)
            yield from _existing(archive.with_name(archive.name + ".part"))
            if target.parent in {LOCAL_MODEL_PATH.parent, _MODELS / "Fun-ASR-Nano"}:
                yield from _legacy_family_paths(asset)

    archived_names = ["Qwen3-ASR-1.7B.zip"]
    for checkpoint, members in _RETIRED_CHECKPOINTS.items():
        yield from _checkpoint_paths(checkpoint, members)
        archived_names.append(checkpoint.name + ".zip")
    for name in archived_names:
        yield from _existing(_DOWNLOADS / name)
        yield from _existing(_DOWNLOADS / (name + ".part"))

    selected_cache = None
    if selected_override is not None and selected_override.url != "local":
        selected_cache = selected_override.cache_dir.name
    for name in _entries(CACHE_ROOT):
        backup = _CACHE_BACKUP.fullmatch(name)
        if name == selected_cache:
            # An interrupted legacy download may leave bytes beside valid weights.
            if not (CACHE_ROOT / name).is_symlink():
                yield from _existing(CACHE_ROOT / name / (MODEL_FILENAME + ".part"))
        elif _CACHE_ID.fullmatch(name):
            yield from override_checkpoint_paths(CACHE_ROOT / name)
        elif backup:
            if not (keep_selected_archives and backup[1] == selected_cache):
                yield from override_checkpoint_paths(CACHE_ROOT / name)
        elif name.startswith(".model-"):
            yield CACHE_ROOT / name


def _remove_entry(parent: int, name: str) -> None:
    # All operations are relative to open directories. Even if a directory
    # becomes a symlink during cleanup, none of its target's files are visited.
    try:
        os.unlink(name, dir_fd=parent)
        return
    except FileNotFoundError:
        return
    except IsADirectoryError:
        pass
    descriptor = os.open(name, _secure_open_flags(directory=True), dir_fd=parent)
    try:
        for entry in os.listdir(descriptor):
            _remove_entry(descriptor, entry)
    finally:
        os.close(descriptor)
    os.rmdir(name, dir_fd=parent)


def require_model_volume_path(path: Path) -> None:
    """Reject a mutation that could touch a separate mount below the models root."""
    root = _MODELS.absolute()
    target = path.absolute()
    if not target.is_relative_to(root):
        return
    for mount, _ in mount_table():
        if mount != root and mount.is_relative_to(root):
            if target.is_relative_to(mount) or mount.is_relative_to(target):
                raise ValueError(f"Detach the nested mount at {mount} before changing {path}")


def remove_model_path(path: Path, *, recursive: bool = False) -> None:
    """Remove one installer-owned path while holding the volume bootstrap lock."""
    require_model_volume_path(path)
    try:
        descriptor = _open_directory_nofollow(path.parent)
    except FileNotFoundError:
        return
    try:
        staging = (
            path.name.startswith(".") and ".capswriter-staging-" in path.name
            or path.parent == CACHE_ROOT and path.name.startswith(".model-")
        )
        if recursive or staging:
            _remove_entry(descriptor, path.name)
        else:
            # Never descend into a directory replacing an expected weight file.
            try:
                os.unlink(path.name, dir_fd=descriptor)
            except FileNotFoundError:
                pass
    finally:
        os.close(descriptor)
