"""Put the repo root on sys.path so `from software import studio` resolves in tests."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]   # .../<repo root>
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
