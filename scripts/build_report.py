#!/usr/bin/env python3
"""Build paper/report.pdf from paper/report.typ and the files in results/."""

from pathlib import Path

import typst

ROOT = Path(__file__).resolve().parents[1]


def build():
    """The PDF as bytes. Without system fonts every machine gives the same file."""
    return typst.compile(
        ROOT / "paper" / "report.typ", root=ROOT, ignore_system_fonts=True
    )


if __name__ == "__main__":
    (ROOT / "paper" / "report.pdf").write_bytes(build())
