"""Paths and pipeline helpers shared by build_base.py, build_extension.py and compose.py."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "reference_pipeline"))
from landing.config import CACHE_DIR, DATA_DIR      # noqa: E402,F401  (LANDING_DATA / LANDING_CACHE)
from landing.data import to_uint8                   # noqa: E402,F401  (the pipeline's normalisation)

OUT_ROOT = CACHE_DIR.parent / "rotation"            # /work/.cache/landing/rotation in Docker
BASE_DIR = OUT_ROOT / "base"
EXT_DIR = OUT_ROOT / "ext_arbitrary"
COMBINED_DIR = OUT_ROOT / "combined"


def open_out(path: Path, n: int, side: int) -> np.memmap:
    """New (n, side, side) uint8 .npy on disk, written in place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path, "w+", np.uint8, (n, side, side))


def write_meta(path: Path, meta: dict) -> None:
    path.write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if not isinstance(v, list)}, indent=2))
