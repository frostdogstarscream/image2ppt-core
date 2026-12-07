"""Central bootstrap for sibling service packages in source distributions."""
from pathlib import Path
import sys
from threading import RLock
_lock = RLock()
def bootstrap(*directories, prioritize=False):
    root = Path(__file__).resolve().parents[3]
    with _lock:
        for directory in directories or ('services/planner/src', 'services/vision/src', 'services/windows'):
            path = str(root / directory)
            if prioritize and path in sys.path:
                sys.path.remove(path)
            if path not in sys.path:
                sys.path.insert(0, path)
