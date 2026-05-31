"""Compatibility shim so the benchmark scripts use the shared `pitch` models.

The original benchmark imported ``from model import MLPRegression``.  We keep
that import working but route it to the single source of truth in
``pitch/models.py`` instead of duplicating the architecture here.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pitch.models import (  # noqa: E402,F401
    LinearRegression,
    MLPRegression,
    MultiLinearRegression,
    MultiMLPRegression,
)
