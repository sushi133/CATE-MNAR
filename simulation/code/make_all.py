"""One-shot reproduction pipeline.
Run: python make_all.py
Writes: grid_*.pkl, np2sls_*.pkl, and the three PNG figures
"""


from __future__ import annotations

import run_grid as grid
import run_np2sls as np2
import plot_figures as plot


def main() -> None:
    grid.main()
    np2.main()
    plot.main()


if __name__ == "__main__":
    main()
