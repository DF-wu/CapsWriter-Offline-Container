"""Descriptor-based access to files in the model and runtime volumes."""

import os
import stat
from pathlib import Path


def _secure_open_flags(*, directory: bool = False) -> int:
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise RuntimeError("secure asset access requires O_NOFOLLOW")
    flags = os.O_RDONLY | nofollow | getattr(os, "O_CLOEXEC", 0)
    if directory:
        directory_flag = getattr(os, "O_DIRECTORY", None)
        if directory_flag is None:
            raise RuntimeError("secure asset access requires O_DIRECTORY")
        flags |= directory_flag
    return flags


def _directory_parts(path: Path) -> tuple[str, ...]:
    parts = []
    for part in path.parts:
        if part in {path.anchor, "", "."}:
            continue
        if part == "..":
            raise ValueError(f"路径不得包含父目录跳转: {path}")
        parts.append(part)
    return tuple(parts)


def _open_directory_nofollow(path: Path, *, create: bool = False) -> int:
    """Open every directory component without ever following a symlink."""

    flags = _secure_open_flags(directory=True)
    descriptor = os.open(path.anchor or ".", flags)
    try:
        for part in _directory_parts(path):
            if create:
                try:
                    os.mkdir(part, mode=0o755, dir_fd=descriptor)
                except FileExistsError:
                    pass
            child = os.open(part, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except Exception:
        os.close(descriptor)
        raise


def _relative_file_parts(path: Path) -> tuple[tuple[str, ...], str]:
    if path.is_absolute():
        raise ValueError(f"相对文件路径不得为绝对路径: {path}")
    parts = _directory_parts(path)
    if not parts:
        raise ValueError(f"文件路径为空: {path}")
    return parts[:-1], parts[-1]


def _open_regular_file_at(root_descriptor: int, relative_path: Path) -> int:
    """Open a regular file below one trusted directory descriptor."""

    directory_parts, filename = _relative_file_parts(relative_path)
    directory_flags = _secure_open_flags(directory=True)
    descriptor = os.dup(root_descriptor)
    try:
        for part in directory_parts:
            child = os.open(part, directory_flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        file_flags = _secure_open_flags() | getattr(os, "O_NONBLOCK", 0)
        file_descriptor = os.open(filename, file_flags, dir_fd=descriptor)
    finally:
        os.close(descriptor)

    try:
        file_stat = os.fstat(file_descriptor)
    except Exception:
        os.close(file_descriptor)
        raise
    if not stat.S_ISREG(file_stat.st_mode):
        os.close(file_descriptor)
        raise ValueError(f"资产不是普通文件: {relative_path}")
    return file_descriptor


def _stable_stat_signature(file_stat: os.stat_result) -> tuple[int, ...]:
    return (
        file_stat.st_dev,
        file_stat.st_ino,
        file_stat.st_mode,
        file_stat.st_nlink,
        file_stat.st_size,
        file_stat.st_mtime_ns,
        file_stat.st_ctime_ns,
    )


def mount_table() -> list[tuple[Path, bytes]]:
    """Read Linux mount points, including same-device bind mounts."""
    rows = []
    with open("/proc/self/mountinfo", "rb") as mounts:
        for line in mounts:
            fields, _, filesystem = line.partition(b" - ")
            path = fields.split()[4]
            # Decode backslashes last. A literal '\040' is escaped as '\134040'.
            for char in (b" ", b"\t", b"\n", b"\\"):
                path = path.replace(f"\\{char[0]:03o}".encode(), char)
            rows.append((Path(os.fsdecode(path)), filesystem.split()[0]))
    return rows
