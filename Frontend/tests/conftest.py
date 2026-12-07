"""Ensure sibling Backend and Frontend packages resolve during pytest discovery."""

from __future__ import annotations

import sys
from pathlib import Path

_FRONTEND_DIR = Path(__file__).resolve().parent.parent
_BACKEND_DIR = _FRONTEND_DIR.parent / "Backend"
for path in (_FRONTEND_DIR, _BACKEND_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
