"""Shared pytest fixtures for VectoGuard-PK automated test suite."""
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vectoguard.engine import VectoGuardEngine


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def engine(project_root: Path) -> VectoGuardEngine:
    eng = VectoGuardEngine(str(project_root / "models"))
    eng.initialize()
    eng.start()
    return eng
