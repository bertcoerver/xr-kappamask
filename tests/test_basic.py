"""Basic import and version tests."""

import xr_kappamask


def test_version():
    """Test that version is defined."""
    assert hasattr(xr_kappamask, "__version__")
    assert isinstance(xr_kappamask.__version__, str)
