#!/usr/bin/env python3
"""Run the full experiment: writes results.json + docs/images/*.png."""
from saffron_grader.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["experiment"]))
