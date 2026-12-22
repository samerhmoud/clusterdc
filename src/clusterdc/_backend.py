"""Selection between the compiled C++ kernels and the pure-NumPy fallback."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType
from typing import Optional

_core: Optional[ModuleType]
try:
    from . import _core  # type: ignore[attr-defined, no-redef]
except ImportError:  # pragma: no cover - exercised only on installs without the extension
    _core = None

_use_cpp = _core is not None and os.environ.get("CLUSTERDC_DISABLE_CPP", "").strip().lower() not in {"1", "true", "yes"}


def has_cpp() -> bool:
    """Whether the compiled extension was built and imported successfully."""
    return _core is not None


def using_cpp() -> bool:
    """Whether the compiled kernels are currently used."""
    return _use_cpp


def cpp() -> Optional[ModuleType]:
    """The compiled module when it is in use, otherwise ``None``."""
    return _core if _use_cpp else None


def set_backend(name: str) -> None:
    """Select ``"cpp"`` (compiled kernels) or ``"python"`` (NumPy fallback)."""
    global _use_cpp
    if name not in {"cpp", "python"}:
        raise ValueError("backend must be 'cpp' or 'python'")
    if name == "cpp" and _core is None:
        raise RuntimeError("the compiled clusterdc._core extension is not available")
    _use_cpp = name == "cpp"


def get_backend() -> str:
    """Name of the active backend: ``"cpp"`` or ``"python"``."""
    return "cpp" if _use_cpp else "python"


@contextmanager
def backend(name: str) -> Iterator[None]:
    """Temporarily switch backend inside a ``with`` block."""
    previous = get_backend()
    set_backend(name)
    try:
        yield
    finally:
        set_backend(previous)


def set_num_threads(n: int) -> None:
    """Number of threads used by the compiled kernels (0 = all cores)."""
    if _core is not None:
        _core.set_num_threads(int(n))


def get_num_threads() -> int:
    """Number of threads used by the compiled kernels (1 without the extension)."""
    return int(_core.get_num_threads()) if _core is not None else 1
