"""Akida v2 variant of the landability pipeline.

Only what differs from v1 lives here (model, quantization/conversion, config). Data loading,
augmentation, metrics and the robustness evaluation are imported unchanged from
pipeline/landing, so v1 and v2 runs are scored on exactly the same sets.
"""
import sys
from pathlib import Path

V2_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_ROOT = V2_ROOT.parent / "pipeline"
if str(REFERENCE_ROOT) not in sys.path:
    sys.path.insert(0, str(REFERENCE_ROOT))                       # makes `import landing` work
