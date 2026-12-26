"""Convenience entry point for the independent GP stencil experiment."""

from pathlib import Path
import sys


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from archive.GP.stencil.run import main

    main()
