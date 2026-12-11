"""Helpers for optional dependencies (package extras)."""

import importlib
from types import ModuleType


def import_optional(module: str, extra: str) -> ModuleType:
    """Import ``module`` or explain which extra provides it.

    Parameters
    ----------
    module : str
        Dotted name of the module to import, e.g. ``'matplotlib.pyplot'``.
    extra : str
        Name of the ``adaptivesswt`` extra that installs it, e.g. ``'plot'``.

    Returns
    -------
    ModuleType
        The imported module.

    Raises
    ------
    ImportError
        If the module is not installed, with the command that installs it.
    """
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(
            f"'{module}' is needed for this function but is not installed. "
            f"Install it with: pip install 'adaptivesswt[{extra}]'"
        ) from e
