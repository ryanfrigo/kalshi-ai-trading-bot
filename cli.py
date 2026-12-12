#!/usr/bin/env python3
"""Run the toolbox CLI from a checkout: ``python cli.py <command>``.

The CLI itself lives in ``kalshi_toolbox/cli.py``; after ``pip install -e .``
the same commands are available as ``kalshi-bot <command>``.
"""
from kalshi_toolbox.cli import main

if __name__ == "__main__":
    main()
