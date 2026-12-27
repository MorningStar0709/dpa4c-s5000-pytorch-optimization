#!/usr/bin/env python3
"""Regenerate all three vector PDF figures and 300 dpi PNG previews from data/.

Usage (from any working directory):
    python3 figures/scripts/make_all_figures.py
"""

from pathlib import Path

from _style import repo_root
from fig1_host_device import make_figure as make_fig1
from fig2_levers import make_figure as make_fig2
from fig3_hardware import make_figure as make_fig3


def main() -> int:
    root = repo_root()
    data_dir = root / "data"
    out_dir = root / "figures"
    for fn in (make_fig1, make_fig2, make_fig3):
        fn(data_dir, out_dir)
    print("All 3 figures regenerated successfully from data/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
