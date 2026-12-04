"""Owner-only directories and files, whatever the umask.

Agent workdirs, agent homes and run output hold prompts, answers and tool
output, and compute nodes are shared: everything the swarm creates for an
agent or a run is made ``0700`` (directories) or ``0600`` (files), set
explicitly after creation so neither a loose umask (``022``) nor a strict
one (``077``, or worse) decides.  An existing directory is tightened too,
and refused if another user owns it (say, a pre-created scratch root in
``/tmp``).
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import os
import stat
import tempfile
from pathlib import Path
from typing import IO, Any

DIR_MODE = 0o700
FILE_MODE = 0o600

_FLAGS = {
    "w": os.O_WRONLY | os.O_CREAT,  # truncated only once the file is checked
    "a": os.O_WRONLY | os.O_CREAT | os.O_APPEND,
}


def open_nofollow(path: Path, flags: int, mode: int = FILE_MODE) -> int:
    """``os.open`` that never follows a symlink at *path* and accepts only a
    regular file owned by this user: a planted link (to a file the runner
    can write) must not be appended to or truncated, and a planted FIFO must
    not block the run (it is opened non-blocking, then refused)."""
    not_regular = f"{path} is not a regular file of yours; refusing to write to it"
    try:
        fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, mode)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError(
                f"{path} is a symbolic link; refusing to follow it"
            ) from None
        if exc.errno == errno.ENXIO:  # a FIFO without a reader, opened for writing
            raise PermissionError(not_regular) from None
        raise
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            raise PermissionError(not_regular)
        # A regular file: back to ordinary blocking I/O for the writes.
        fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) & ~os.O_NONBLOCK)
    except BaseException:
        os.close(fd)
        raise
    return fd


#: Linux: open a path without needing permissions on it and without
#: blocking; the mode is then changed through ``/proc/self/fd``.
_O_PATH = getattr(os, "O_PATH", 0)


def _secure_dir(path: Path, *, follow: bool) -> None:
    """Make an existing directory ``0700`` through a descriptor, so nothing
    can be swapped in between the check and the change: refuse a symlink
    (unless *follow*), a non-directory and a directory of another user.
    Works on a directory created as ``0000`` (umask ``0777``) too."""
    flags = (_O_PATH or (os.O_RDONLY | os.O_NONBLOCK)) | (
        0 if follow else os.O_NOFOLLOW
    )
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError(
                f"{path} is a symbolic link; refusing to use it"
            ) from None
        raise
    try:
        info = os.fstat(fd)
        if stat.S_ISLNK(info.st_mode):  # O_PATH | O_NOFOLLOW opens the link itself
            raise PermissionError(f"{path} is a symbolic link; refusing to use it")
        if not stat.S_ISDIR(info.st_mode):
            raise PermissionError(f"{path} is not a directory")
        if info.st_uid != os.getuid():
            raise PermissionError(
                f"{path} belongs to another user; refusing to keep private data there"
            )
        if _O_PATH and os.path.isdir("/proc/self/fd"):
            os.chmod(f"/proc/self/fd/{fd}", DIR_MODE)  # the inode opened, not the path
        else:
            os.fchmod(fd, DIR_MODE)
    finally:
        os.close(fd)


def private_dir(path: Path, *, follow_symlinks: bool = True) -> Path:
    """Create *path* and any missing parents as ``0700`` directories, and
    tighten *path* itself if it already existed.

    Every directory created here is then checked through an ``O_NOFOLLOW``
    descriptor: if another user won a race and put something at the path
    first, ``mkdir`` fails and the check refuses a link or a directory that
    is not ours.  An existing *path* is followed if it is a symlink only
    with ``follow_symlinks=True`` (a user's own ``--out``); use ``False``
    for directories at predictable, shared locations.
    """
    path = Path(path)
    missing = []
    node = path
    while not os.path.lexists(node):
        missing.append(node)
        node = node.parent
    for directory in reversed(missing):
        with contextlib.suppress(FileExistsError):  # checked just below
            os.mkdir(directory, DIR_MODE)
        _secure_dir(directory, follow=False)
    if not missing:
        _secure_dir(path, follow=follow_symlinks)
    return path


def private_open(path: Path, mode: str = "a", encoding: str = "utf-8") -> IO[Any]:
    """``open`` for writing (``"w"``, ``"a"``, ``"wb"``, ``"ab"``) that
    creates the file as ``0600`` and tightens an existing one."""
    fd = open_nofollow(path, _FLAGS[mode.replace("b", "")])
    try:
        os.fchmod(fd, FILE_MODE)
        if mode.startswith("w"):
            os.ftruncate(fd, 0)
        if "b" in mode:
            return os.fdopen(fd, mode)
        return os.fdopen(fd, mode, encoding=encoding)
    except BaseException:
        os.close(fd)
        raise


def write_private(path: Path, data: str | bytes) -> None:
    """Write *data* to *path* as a ``0600`` file."""
    with private_open(path, "wb" if isinstance(data, bytes) else "w") as fh:
        fh.write(data)


def write_private_atomic(path: Path, data: str) -> None:
    """Replace *path* atomically (a temp file in the same directory, then a
    rename) with a ``0600`` file.  ``mkstemp`` alone is not enough: its
    ``0600`` is still filtered by the umask, giving ``0000`` under ``0777``."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            os.fchmod(fh.fileno(), FILE_MODE)
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
