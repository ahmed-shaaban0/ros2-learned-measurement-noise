"""The numbers in the README and the report are those of the result files."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("typst")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from check_numbers import check  # noqa: E402


def test_numbers_in_the_documents():
    assert check() == []
