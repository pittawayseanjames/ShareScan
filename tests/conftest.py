import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
TESTS = str(Path(__file__).resolve().parent)
for p in (ROOT, TESTS):
    if p not in sys.path:
        sys.path.insert(0, p)
