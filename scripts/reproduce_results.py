#!/usr/bin/env python3
"""Genuinely recompute published CT-IDP scientific results from artifacts (wraps `ct_idp.cli.main_reproduce`)."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ct_idp.cli import main_reproduce

if __name__ == "__main__":
    main_reproduce()
