"""Ownership of a run's output directory.

A run holds an exclusive lock on ``<out>/.lock`` from before it repairs
and reads ``results.jsonl``/``quarantine.jsonl`` until its last append:
two runs sharing ``--out`` would otherwise redo each other's items or cut
off each other's in-progress records.  The lock is an advisory ``flock``,
released by the kernel when the process exits, so a crashed run never
leaves a stale lock.  On a file system without ``flock`` support the run
goes ahead with a warning.
"""

from __future__ import annotations

import errno
import fcntl
import logging
import os
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from exaforge.swarm.private import FILE_MODE

logger = logging.getLogger(__name__)

LOCK_FILE = ".lock"

#: flock errors meaning "not supported here" rather than "held".
_UNSUPPORTED = {errno.ENOLCK, errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL}


class OutputDirError(RuntimeError):
    """The output directory cannot be used for this run."""


class OutputDirBusyError(OutputDirError):
    """Another run holds the output directory's lock."""


class OutputDirLock:
    """``with OutputDirLock(out):`` holds ``<out>/.lock`` exclusively."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)
        self.path = self.out_dir / LOCK_FILE
        self._fd: int | None = None

    def __enter__(self) -> OutputDirLock:
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, FILE_MODE)
        try:
            os.fchmod(fd, FILE_MODE)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = os.pread(fd, 512, 0).decode(errors="replace").strip()
            os.close(fd)
            raise OutputDirBusyError(
                f"{self.out_dir} is in use by another run "
                f"({holder or 'holder unknown'}); use a different --out, or wait "
                "for that run to finish"
            ) from None
        except OSError as exc:
            os.close(fd)
            if exc.errno not in _UNSUPPORTED:
                raise
            logger.warning(
                "cannot lock %s (%s): concurrent runs on this directory are not "
                "prevented",
                self.path,
                exc.strerror,
            )
            return self
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        os.ftruncate(fd, 0)
        os.pwrite(
            fd,
            f"pid {os.getpid()} on {socket.gethostname()} since {started}\n".encode(),
            0,
        )
        self._fd = fd
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._fd is not None:
            os.close(self._fd)  # closing the descriptor releases the lock
            self._fd = None

    def check_free(self) -> None:
        """Raise :class:`OutputDirBusyError` now if another run holds the
        lock (a fail-fast probe; the run itself takes the lock for real)."""
        with self:
            pass
