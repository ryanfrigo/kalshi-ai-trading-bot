#!/usr/bin/env python3
"""Compatibility entry point for the read-only portfolio report.

    python3 -SB scripts/portfolio_risk.py --demo
"""

from pathlib import Path
import sys

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kalshi_toolbox.risk.position_report import collect, family_of, main, summarize

__all__ = ["collect", "family_of", "main", "summarize"]


if __name__ == "__main__":
    main()
