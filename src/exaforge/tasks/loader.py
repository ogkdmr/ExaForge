"""Load user-provided task classes from a folder or an importable module.

A *custom* task is referenced as ``"<module>:<ClassName>"``.  When a
``search_path`` (the user's task folder) is given, ``<module>`` is
resolved to ``<search_path>/<module>.py`` and loaded under a unique
module name, so two folders that both call their file ``task.py`` do not
collide.  The folder is also put on ``sys.path`` so the task can import
sibling modules.  Without a ``search_path`` the module is imported
normally.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any, Optional

from .base import BaseTask


def load_task_class(
    class_path: str, search_path: Optional[Path] = None
) -> type[BaseTask]:
    """Resolve ``"module:Class"`` to a :class:`BaseTask` subclass."""
    cls = load_class(class_path, search_path)
    if not (isinstance(cls, type) and issubclass(cls, BaseTask)):
        raise TypeError(f"{class_path!r} is not a BaseTask subclass")
    return cls


def load_class(class_path: str, search_path: Optional[Path] = None) -> Any:
    """Resolve ``"module:Name"`` to the named attribute of the module.

    Same loading rules as :func:`load_task_class` (unique module names
    per folder, folder on ``sys.path``) but without the type check, so
    other plug-in points (e.g. swarm tasks) can reuse it.
    """
    module_ref, sep, cls_name = class_path.partition(":")
    if not sep or not module_ref or not cls_name:
        raise ValueError(
            f"class_path must look like 'module:ClassName', got {class_path!r}"
        )

    if search_path is not None:
        root = Path(search_path).resolve()
        file = root / (module_ref.replace(".", "/") + ".py")
        if not file.is_file():
            raise FileNotFoundError(
                f"Task module {module_ref!r} not found at {file}"
            )
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        digest = hashlib.sha1(str(file).encode()).hexdigest()[:10]
        mod_name = f"_exaforge_task_{digest}_{file.stem}"
        module = sys.modules.get(mod_name)
        if module is None:
            spec = importlib.util.spec_from_file_location(mod_name, file)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(mod_name, None)
                raise
    else:
        module = importlib.import_module(module_ref)

    try:
        return getattr(module, cls_name)
    except AttributeError:
        raise ImportError(
            f"Module {module_ref!r} has no class {cls_name!r}"
        ) from None
