"""Paths used by the tests; nothing depends on the current directory or on files outside the
repository."""
import importlib.util
from pathlib import Path

import mpmath as mp
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_module(path):
    """Import a script of the repository by file name."""
    path = Path(path)
    spec = importlib.util.spec_from_file_location(f"_unica_{path.parent.name}_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _default_precision():
    """Every test starts at mpmath's default precision, so that no test depends on another one."""
    with mp.workdps(15):
        yield


@pytest.fixture(scope="session")
def root():
    return ROOT


@pytest.fixture(scope="session")
def box():
    return load_module(ROOT / "examples" / "box" / "derive_de.py")
