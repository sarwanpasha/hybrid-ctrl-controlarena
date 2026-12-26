#!/usr/bin/env python3
"""CLI entry point for HYBRID-CTRL evaluations.

Examples
--------
    python scripts/run_eval.py --config configs/shade_arena.yaml --smoke-test
    python scripts/run_eval.py --config configs/bash_arena.yaml \\
        --audit-budgets 0.5%,1%,2%,5% --output-dir results/bash_arena
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from hybrid_ctrl.harness.runner import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
