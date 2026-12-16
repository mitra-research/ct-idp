#!/usr/bin/env python3
"""Unified CT-IDP standalone inference CLI (wraps `ct_idp.cli.main_infer`)."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ct_idp.cli import main_infer

if __name__ == "__main__":
    main_infer()
