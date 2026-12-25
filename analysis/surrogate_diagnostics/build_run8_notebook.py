"""Build the run8 overview for the matched PSO-seed lambda comparison.

Use the ligoopt Python executable and --execute to render saved diagnostics.
This reads artifacts without production training, PSO, or power simulations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_run7_notebook import build_for_run, execute_notebook


TARGET = Path(__file__).resolve().parent / "results_overview_run8.ipynb"


def build_notebook():
    return build_for_run(8, 7, 10.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Execute all cells and save tables and figures.")
    args = parser.parse_args()
    notebook = build_notebook()
    if args.execute:
        execute_notebook(notebook, TARGET)
    TARGET.write_text(json.dumps(notebook, indent=1) + "\n")
    print(TARGET)


if __name__ == "__main__":
    main()
