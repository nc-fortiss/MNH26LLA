"""Crops <-> full 512x512 frames. No rotation logic lives here.

Each rendered frame was cut into four 256x256 crops, stored as four consecutive rows
(quadrant 0, 1, 2, 3). They tile back seamlessly in this layout (verified on the data:
edge mismatch ~0.06 between neighbours vs ~0.72 for random pairs):

    ┌────┬────┐
    │ 0  │ 1  │
    ├────┼────┤
    │ 2  │ 3  │
    └────┴────┘

Always stitch the RAW float radiance (X.npy), not the uint8 cache: the cache was normalised per
crop, so stitched cache crops would show brightness jumps at the seams.
"""
import numpy as np

QUAD_LAYOUT = ((0, 1), (2, 3))
CROP = 256                          # crop side in pixels
FRAME = 2 * CROP                    # frame side in pixels
CELL = 16                           # pixels per label cell
CROP_CELLS = CROP // CELL           # 16 cells per crop side
FRAME_CELLS = FRAME // CELL         # 32 cells per frame side


def quadrant_origin(q: int) -> tuple[int, int]:
    """Top-left pixel (row, col) of quadrant q inside the frame."""
    for r, row in enumerate(QUAD_LAYOUT):
        if q in row:
            return r * CROP, row.index(q) * CROP
    raise ValueError(f"quadrant must be 0..3, got {q}")


def quadrant_center(q: int) -> tuple[float, float]:
    """Centre of quadrant q in frame pixel coordinates (pixel centres are integers)."""
    r0, c0 = quadrant_origin(q)
    half = (CROP - 1) / 2
    return r0 + half, c0 + half


def n_frames(index_df) -> int:
    """Number of frames; fails loudly unless every frame is 4 consecutive rows, quadrants 0..3."""
    n = len(index_df)
    if n % 4:
        raise ValueError(f"{n} crops is not a multiple of 4")
    quads = index_df["quadrant"].to_numpy().reshape(-1, 4)
    ids = index_df["frame_id"].to_numpy().reshape(-1, 4)
    if not (quads == [0, 1, 2, 3]).all():
        raise ValueError("crops are not ordered as quadrants 0,1,2,3 per frame")
    if not (ids == ids[:, :1]).all():
        raise ValueError("4 consecutive rows do not share one frame_id")
    return n // 4


def _assemble(parts, side: int) -> np.ndarray:
    """parts[q] for q in 0..3 -> one array twice the side, following QUAD_LAYOUT."""
    out = np.empty((2 * side, 2 * side), dtype=parts[0].dtype)
    for r, row in enumerate(QUAD_LAYOUT):
        for c, q in enumerate(row):
            out[r * side:(r + 1) * side, c * side:(c + 1) * side] = parts[q]
    return out


def _split(whole: np.ndarray, side: int) -> np.ndarray:
    """Inverse of _assemble: (2*side, 2*side) -> (4, side, side) in quadrant order."""
    out = np.empty((4, side, side), dtype=whole.dtype)
    for r, row in enumerate(QUAD_LAYOUT):
        for c, q in enumerate(row):
            out[q] = whole[r * side:(r + 1) * side, c * side:(c + 1) * side]
    return out


def assemble_image(X, f: int) -> np.ndarray:
    """(512, 512) float32 frame f from the (N, 256, 256) crop array (rows 4f..4f+3)."""
    return _assemble(np.asarray(X[4 * f:4 * f + 4], dtype=np.float32), CROP)


def assemble_grid(arr, f: int) -> np.ndarray:
    """(32, 32) per-cell grid of frame f from any (N, 16, 16) array (clear, y, valid, slope)."""
    return _assemble(np.asarray(arr[4 * f:4 * f + 4]), CROP_CELLS)


def split_image(frame: np.ndarray) -> np.ndarray:
    """(512, 512) -> (4, 256, 256) crops in quadrant order."""
    return _split(frame, CROP)


def split_grid(grid: np.ndarray) -> np.ndarray:
    """(32, 32) -> (4, 16, 16) grids in quadrant order."""
    return _split(grid, CROP_CELLS)
