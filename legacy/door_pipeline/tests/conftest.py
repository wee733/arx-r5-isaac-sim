# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0

"""Make ``arx_door`` and the shared ``helpers`` module importable for door tests.

Tests are grouped by pipeline stage (``scene``, ``demos``, ``skillgen``,
``dataset``) plus ``shared`` for cross-stage runtime and contract checks.
"""

from pathlib import Path
import sys

TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS.parent), str(TESTS)]
