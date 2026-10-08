"""v2 settings: the v1 Config plus the knobs that only exist on Akida v2."""
from dataclasses import dataclass
from pathlib import Path

from . import V2_ROOT
from landing.config import Config

RUNS_DIR = V2_ROOT / "runs"


@dataclass
class V2Config(Config):
    # model defaults = the v1 submission architecture (big_relight_gen), so a plain run is a port
    stem_filters: int = 32
    widths: tuple = (64, 128, 256)
    extra_blocks: tuple = (256, 256)          # plain blocks at 16x16 (as in v1)
    augment: str = "rot+relight"

    # --- v2-only features ---
    activation: str = "relu6"                 # relu6 | relu | gelu | silu | leaky  (v1: relu6 only)
    weight_bits: int = 4                      # 4 or 8 (v1: 4)
    activation_bits: int = 4                  # 4 or 8 (v1: 4)
    res_blocks: int = 0                       # residual blocks (Add) at 16x16, after extra_blocks
    res_type: str = "res"                     # "res": dw3x3 + pw | "invres": dw kxk, expand, project (ConvNeXt-like)
    res_kernel: int = 7                       # depthwise kernel of "invres" blocks (3, 5 or 7)
    res_expand: int = 2                       # width multiplier inside "invres" blocks
    skip32: int = 0                           # >0: channels of a 32x32 -> 16x16 shortcut (Concatenate)
    context: bool = False                     # 16 -> 8 -> 4 and back up (DepthwiseConv2DTranspose, Add)
    stem_kernel: int = 3                      # input layer kernel (v2: 3, 5 or 7)

    @property
    def run_dir(self) -> Path:
        return RUNS_DIR / self.run_name
