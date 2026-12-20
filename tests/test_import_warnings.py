"""Importing the toolkit must leave a host application's warnings visible."""

from pathlib import Path
import runpy
import warnings

import pytest


@pytest.mark.parametrize("category", [RuntimeWarning, ResourceWarning, DeprecationWarning])
def test_import_preserves_the_callers_warning_policy(category):
    source = (
        Path(__file__).resolve().parents[1] / "kalshi_toolbox/strategies/portfolio/optimizer.py"
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="host diagnostic", category=category)
        # Run the module body even if other tests have already imported it.
        # Use a separate namespace so existing classes and instances stay intact.
        runpy.run_path(str(source))
        with pytest.raises(category, match="host diagnostic"):
            warnings.warn("host diagnostic", category, stacklevel=1)
