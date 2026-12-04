"""Ownership of a run's output directory.

**Lock.**  A run holds an exclusive lock on ``<out>/.lock`` from before it
repairs and reads ``results.jsonl``/``quarantine.jsonl`` until its last
append: two runs sharing ``--out`` would otherwise redo each other's items
or cut off each other's in-progress records.  The lock is an advisory
``flock``, released by the kernel when the process exits, so a crashed run
never leaves a stale lock.  On a file system without ``flock`` support the
run goes ahead with a warning.

**Job identity.**  ``<out>/run_manifest.json`` records which job the
directory holds (:data:`IDENTITY_FIELDS`): the task bundle's hash, the
items file's hash, the harness and its resolved executable, the served
model, and the effective ``timeout_s``, ``max_tokens`` and
``env_passthrough``.  A run resumes the directory, reusing its completed
IDs, only if those match; ``--force-resume`` overrides.  The harness
version is recorded and a change is warned about, not refused; the
endpoints, which change with every allocation, are recorded only.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import hmac
import json
import logging
import os
import secrets
import socket
import tempfile
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from exaforge.swarm.private import FILE_MODE, open_nofollow, write_private_atomic

logger = logging.getLogger(__name__)

LOCK_FILE = ".lock"
MANIFEST_FILE = "run_manifest.json"
KEY_FILE = ".identity_key"

#: What must match for a run to resume an output directory: what the agents
#: run (task bundle, items, harness executable, model) and the settings that
#: change how they run or how their answers are judged.  Scheduling knobs
#: (-k, retries, --limit) and the endpoints are left out, and so is the
#: harness version: harnesses update themselves (Claude Code does), so a new
#: version is recorded and warned about instead of refused.
IDENTITY_FIELDS = (
    "bundle_sha256",
    "items_sha256",
    "harness",
    "harness_binary",
    "model",
    "timeout_s",
    "max_tokens",
    "env_passthrough",
)

#: What the manifest's history records for every job identity it saw.
PROVENANCE_FIELDS = (*IDENTITY_FIELDS, "harness_version")

#: flock errors meaning "not supported here" rather than "held".
_UNSUPPORTED = {errno.ENOLCK, errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL}


class OutputDirError(RuntimeError):
    """The output directory cannot be used for this run."""


class OutputDirBusyError(OutputDirError):
    """Another run holds the output directory's lock."""


class ResumeMismatchError(OutputDirError):
    """The output directory holds the results of a different job."""


class OutputDirLock:
    """``with OutputDirLock(out):`` holds ``<out>/.lock`` exclusively."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)
        self.path = self.out_dir / LOCK_FILE
        self._fd: int | None = None

    def __enter__(self) -> OutputDirLock:
        fd = open_nofollow(self.path, os.O_RDWR | os.O_CREAT)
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
        holder = f"pid {os.getpid()} on {socket.gethostname()} since {started}\n"
        try:
            os.ftruncate(fd, 0)
            os.pwrite(fd, holder.encode(), 0)
        except BaseException:
            os.close(fd)  # releases the lock: never keep it on a failed start
            raise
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


# ---------------------------------------------------------------------------
# Job identity
# ---------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bundle_sha256(bundle_dir: Path, extra_files: Iterable[Path] = ()) -> str:
    """Hash of a task bundle: the relative path and content of every file
    in it (``__pycache__``, ``*.pyc`` and ``.git`` skipped), plus
    *extra_files* it uses from elsewhere (a template or schema).  Run
    output and scratch never live inside a bundle (the CLI refuses it), so
    nothing else is left out.  A symlinked directory, whose files a
    directory walk would miss, is refused with ``ValueError``."""
    root = Path(bundle_dir).resolve()
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink() and path.is_dir():
            # rglob does not enter it, so its files would be left out.
            raise ValueError(
                f"bundle {root} contains a symlinked directory, "
                f"{path.relative_to(root)}; copy it into the bundle instead"
            )
        if not path.is_file() or path.suffix == ".pyc":
            continue
        if {"__pycache__", ".git"} & set(path.relative_to(root).parts):
            continue
        files.append((str(path.relative_to(root)), path))
    files += sorted((str(Path(p).resolve()), Path(p)) for p in extra_files)
    digest = hashlib.sha256()
    for name, path in files:
        digest.update(f"{name}\0{file_sha256(path)}\0".encode())
    return digest.hexdigest()


def check_resume(
    out_dir: Path,
    identity: dict[str, Any],
    *,
    force: bool,
    data_files: Sequence[Path],
) -> list[str]:
    """Whether a run with *identity* may use *out_dir*: raise
    :class:`ResumeMismatchError` if the directory holds another job's
    results (or results with no manifest), unless *force*.  Returns what
    differs."""
    out_dir = Path(out_dir)
    manifest = out_dir / MANIFEST_FILE
    if manifest.is_symlink():
        raise PermissionError(f"{manifest} is a symbolic link; refusing to follow it")
    if manifest.is_file():
        recorded = json.loads(manifest.read_text(encoding="utf-8"))
        changed = [
            f"{field}: {recorded.get(field)!r} -> {identity.get(field)!r}"
            for field in IDENTITY_FIELDS
            if recorded.get(field) != identity.get(field)
        ]
        problem = (
            f"{out_dir} holds results of a different job ({'; '.join(changed)})"
            if changed
            else ""
        )
    else:
        has_results = any(p.is_file() and p.stat().st_size > 0 for p in data_files)
        changed = [f"no {MANIFEST_FILE}"] if has_results else []
        problem = (
            f"{out_dir} has results but no {MANIFEST_FILE} (an older run?), so "
            "they cannot be matched to this job"
            if has_results
            else ""
        )
    if problem and not force:
        raise ResumeMismatchError(
            f"{problem}. Use a fresh --out, or --force-resume to reuse its "
            "completed items anyway"
        )
    return changed


def _provenance(identity: dict[str, Any]) -> dict[str, Any]:
    return {field: identity.get(field) for field in PROVENANCE_FIELDS}


def record_manifest(out_dir: Path, identity: dict[str, Any], *, forced: bool) -> None:
    """Write *identity* as the directory's ``run_manifest.json``.

    Its top level is the identity the next run is compared with.  Earlier
    identities are kept: ``history`` gains an entry whenever the identity
    (or the harness version) changes or a run is forced, and ``forced``
    stays true once any run mixed in another job's results.
    """
    path = Path(out_dir) / MANIFEST_FILE
    previous: dict[str, Any] = {}
    if path.is_file() and not path.is_symlink():
        previous = json.loads(path.read_text(encoding="utf-8"))
    old_version, new_version = (
        previous.get("harness_version"),
        identity.get("harness_version"),
    )
    if previous and old_version != new_version:
        logger.warning(
            "harness version changed from %r to %r: %s now holds results of both",
            old_version,
            new_version,
            out_dir,
        )
    history = list(previous.get("history") or [])
    if previous and not history:  # a manifest from before the history
        history.append(
            {**_provenance(previous), "recorded_at": previous.get("updated_at")}
        )
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    entry = {**_provenance(identity), "recorded_at": now, "forced": forced}
    if forced or not history or _provenance(history[-1]) != _provenance(identity):
        history.append(entry)
    record = {
        **identity,
        "updated_at": now,
        "forced": forced or bool(previous.get("forced")),
        "history": history,
    }
    write_private_atomic(path, json.dumps(record, indent=2) + "\n")


def claim_output_dir(
    out_dir: Path,
    identity: dict[str, Any],
    *,
    force: bool,
    data_files: Sequence[Path],
) -> None:
    """:func:`check_resume`, then record this job (call with the lock held)."""
    changed = check_resume(out_dir, identity, force=force, data_files=data_files)
    if changed:
        logger.warning(
            "--force-resume: reusing %s despite %s", out_dir, "; ".join(changed)
        )
    record_manifest(out_dir, identity, forced=bool(changed))


def output_dir_key(out_dir: Path) -> bytes:
    """The directory's secret for fingerprinting values in the job identity:
    32 random bytes, kept ``0600`` in ``<out>/.identity_key`` and made on
    first use.  It is created atomically (a temp file linked into place), so
    a concurrent creator's key wins and nobody reads a half-written one."""
    path = Path(out_dir) / KEY_FILE
    try:
        with os.fdopen(open_nofollow(path, os.O_RDONLY), "rb") as fh:
            key = bytes.fromhex(fh.read().decode("ascii").strip())
    except FileNotFoundError:
        pass
    else:
        if len(key) != 32:
            raise ValueError(f"{path} does not hold a 32-byte key")
        return key
    fd, tmp = tempfile.mkstemp(dir=str(out_dir), prefix=f"{KEY_FILE}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="ascii") as fh:
            os.fchmod(fh.fileno(), FILE_MODE)
            fh.write(secrets.token_hex(32) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        with contextlib.suppress(FileExistsError):  # another run made it first
            os.link(tmp, path)
    finally:
        os.unlink(tmp)
    return output_dir_key(out_dir)


def fingerprint(key: bytes, value: str | None) -> str | None:
    """A keyed fingerprint of *value* for the job identity (``None`` when
    unset): changes are detected, but the manifest never holds the value,
    and fingerprints cannot be matched across output directories."""
    if value is None:
        return None
    return "hmac-sha256:" + hmac.new(key, value.encode(), "sha256").hexdigest()
