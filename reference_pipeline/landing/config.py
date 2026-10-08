"""Every path and knob in one place, so experiments differ only by command-line flags."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Raw release (float16 radiance). Override with LANDING_DATA, e.g. on the GPU server.
DATA_DIR = Path(os.environ.get(
    "LANDING_DATA", ROOT / "mnh26lla" / "release_v4-20261005T104215Z-1-001" / "release_v4"))

# Preprocessed uint8 copy of the data. Kept outside OneDrive (fast disk, no syncing of 500 MB).
CACHE_DIR = Path(os.environ.get("LANDING_CACHE", Path.home() / ".cache" / "landing" / "selene_v4"))

RUNS_DIR = ROOT / "runs"


@dataclass
class Config:
    run_name: str = "unnamed"
    seed: int = 0

    # --- model (see model.py; defaults reproduce the 14k-param reference model) ---
    stem_filters: int = 16                  # first conv, runs on the HRC input unit
    widths: tuple = (32, 64, 128)           # one stride-2 separable block each: 128 -> 64 -> 32 -> 16
    extra_blocks: tuple = ()                # extra separable blocks at 16x16 (cheap on NPs, widen receptive field)

    # --- float training ---
    epochs: int = 40
    batch_size: int = 32
    lr: float = 2e-3
    augment: str = "rot"                    # "none" or "+"-combination of flip_rot90 / rot / lowsun / relight / albedo
    lowsun_p: float = 0.5                   # share of crops given sun shading (when "lowsun" is on)
    sun_range: tuple = (2.0, 40.0)          # target sun elevations for lighting augmentation, both directions
    relight_p: float = 0.5                  # share of crops replaced by a relit copy (when "relight" is on)
    albedo_p: float = 0.5                   # share of crops multiplied by a random albedo field (when "albedo" is on)
    albedo_sigma: float = 0.35              # max spread of log-albedo; 0.35 ~ factor 2 bright/dark (mare vs highland)
    train_cache: str = ""                   # folder with train/{x,y,valid}.npy of a prepared dataset (e.g. Ahmed's
                                            # rotation sets); "" = CACHE_DIR. Val is always CACHE_DIR's.
    epoch_crops: int = 0                    # crops per epoch; 0 = the whole training set. Set it to 5972 (the
                                            # original train size) so bigger prepared datasets get the same
                                            # number of training steps as the online augmentations

    # --- quantization + QAT (Akida v1 rules) ---
    calib_samples: int = 1024
    qat_epochs: int = 10
    qat_lr: float = 1e-4

    # --- Akida evaluation ---
    akida_eval_n: int = 0                   # 0 = whole val split in the simulator

    # --- smoke test: tiny subsets, 1-2 epochs ---
    quick: bool = False

    extra: dict = field(default_factory=dict)

    @property
    def run_dir(self) -> Path:
        return RUNS_DIR / self.run_name
