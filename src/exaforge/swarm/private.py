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
import os
from pathlib import Path
from typing import IO, Any

DIR_MODE = 0o700
FILE_MODE = 0o600

_FLAGS = {
    "w": os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
    "a": os.O_WRONLY | os.O_CREAT | os.O_APPEND,
}


def private_dir(path: Path) -> Path:
    """Create *path* and any missing parents as ``0700`` directories, and
    tighten *path* itself if it already existed."""
    path = Path(path)
    missing = []
    node = path
    while not node.exists():
        missing.append(node)
        node = node.parent
    for directory in reversed(missing):
        with contextlib.suppress(FileExistsError):
            directory.mkdir(mode=DIR_MODE)
        os.chmod(directory, DIR_MODE)
    if not missing:
        if path.stat().st_uid != os.getuid():
            raise PermissionError(
                f"{path} belongs to another user; refusing to keep private data there"
            )
        os.chmod(path, DIR_MODE)
    return path


def private_open(path: Path, mode: str = "a", encoding: str = "utf-8") -> IO[Any]:
    """``open`` for writing (``"w"``, ``"a"``, ``"wb"``, ``"ab"``) that
    creates the file as ``0600`` and tightens an existing one."""
    fd = os.open(path, _FLAGS[mode.replace("b", "")], FILE_MODE)
    try:
        os.fchmod(fd, FILE_MODE)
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
