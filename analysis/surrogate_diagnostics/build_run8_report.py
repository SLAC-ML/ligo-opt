"""Refresh run8's matched-seed findings from saved diagnostic artifacts."""

from .build_run78_reports import build_report


if __name__ == "__main__":
    build_report(8, 7)
