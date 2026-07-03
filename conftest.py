"""Shared pytest bootstrap for every suite under software/.

Puts software/ (for the bare `studio_kit` package and `software.*` namespaces) and
software/pore/ (for pore's flat modules + the shared `core` package) on sys.path, so
`import studio_kit`, `import app`, `from core import ...` resolve no matter which suite
pytest is collecting. Hoisted here from the former pore/ and particle/tests/ conftests.
"""
import sys
from pathlib import Path

_SOFTWARE = Path(__file__).resolve().parent
for _p in (_SOFTWARE, _SOFTWARE / "pore"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
