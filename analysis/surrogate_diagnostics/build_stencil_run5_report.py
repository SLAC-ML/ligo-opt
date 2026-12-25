"""Build completed stencil run5 findings from saved checkpoint/grid audits."""
from pathlib import Path
import sys

# Support direct-script and module execution from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.surrogate_diagnostics.stencil_beam_report import main


if __name__ == '__main__':
    main()
