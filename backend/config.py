"""Load backend settings from backend/.env before audio libraries run."""

import os
from pathlib import Path

from src.env_file import load_env

ROOT = Path(__file__).resolve().parents[1]
load_env(Path(__file__).with_name('.env'))

cache = Path(os.environ.get('NUMBA_CACHE_DIR', '.numba_cache'))
if not cache.is_absolute():
    cache = ROOT / cache
cache.mkdir(parents=True, exist_ok=True)
os.environ['NUMBA_CACHE_DIR'] = str(cache)


def artifacts_path():
    value = Path(os.environ.get('QBH_ARTIFACTS', 'artifacts/qbh_pitch_combined_v2'))
    return value if value.is_absolute() else ROOT / value
