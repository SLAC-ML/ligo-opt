"""Refresh run7's findings from saved diagnostic artifacts."""

from .build_run78_reports import build_report


if __name__ == "__main__":
    build_report(7, 5)
