"""The usage example of the README runs as written (doctest)."""

import doctest
from pathlib import Path

README = Path(__file__).resolve().parent.parent / 'README.md'


def test_readme_example():
    result = doctest.testfile(
        str(README), module_relative=False, optionflags=doctest.NORMALIZE_WHITESPACE
    )
    assert result.attempted > 0
    assert result.failed == 0
