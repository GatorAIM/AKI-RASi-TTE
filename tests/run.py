"""Run only the portable synthetic checks against the source in this checkout."""

import importlib
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "scripts", "tests")]
for folder, package in (("src/tte_acei_arb", "tte_acei_arb."), ("scripts", "")):
    for path in sorted((ROOT / folder).glob("*.py")):
        module = importlib.import_module(package + path.stem)
        if Path(module.__file__).resolve() != path:
            raise ImportError(f"Unexpected import location for {path.name}")

suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_*.py")
result = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(0 if result.wasSuccessful() else 1)
