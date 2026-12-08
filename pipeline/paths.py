"""
pipeline/paths.py — one place that decides where project files live.

Every model directory and config file in NETRA-DR is referred to by a
project-relative path such as ``"models/grading"`` or
``"configs/preprocessing.json"``. Earlier versions opened those paths relative
to the *current working directory*, so the app only worked when started from
the repository root. ``project_path()`` resolves them against the repository
root instead, so the app behaves the same from any directory.

Absolute paths (for example a temporary directory used in a test) are
returned unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

# pipeline/paths.py -> pipeline/ -> repository root
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def project_path(path: Union[str, Path]) -> Path:
    """Return ``path`` as an absolute path, resolving relative paths against PROJECT_ROOT."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p
