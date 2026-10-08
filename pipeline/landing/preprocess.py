"""Input normalisation shared by training, relighting and the chip (numpy only, no TensorFlow)."""
import numpy as np


def to_uint8(x: np.ndarray) -> np.ndarray:
    """(N, H, W) float radiance -> (N, H, W) uint8: divide each crop by its own 99th percentile,
    clip to [0, 1], scale to 0..255. Exactly what the model (and the AKD1000) receives."""
    x = x.astype(np.float32)
    p99 = np.percentile(x.reshape(len(x), -1), 99, axis=1)[:, None, None]
    return np.round(np.clip(x / np.maximum(p99, 1e-6), 0, 1) * 255).astype(np.uint8)
