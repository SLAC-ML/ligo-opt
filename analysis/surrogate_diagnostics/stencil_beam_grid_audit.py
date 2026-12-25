"""Run5 versus runs1–4 on the same cached grid, including local ranking.

Run after stencil run5 finishes. Reads saved costs and models; no new powers.
"""

from .stencil_replenishment_grid_audit import main as grid_main


def main(argv=None):
    grid_main(argv, run_numbers=(1, 2, 3, 4, 5), focus_run=5)


if __name__ == '__main__':
    main()
