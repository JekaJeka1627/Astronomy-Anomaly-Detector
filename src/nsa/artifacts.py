
from __future__ import annotations
import numpy as np

def is_meteor(ang_velocity_deg_s: float) -> bool:
    return ang_velocity_deg_s > 5.0

def star_twinkle_variance(luma_series: np.ndarray) -> float:
    return float(np.var(luma_series))

def is_lens_reflection(centroid_series_px) -> bool:
    return False
