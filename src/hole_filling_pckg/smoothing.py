"""
Filename: smoothing.py
Author: Matúš Moravčík xmorav48
Brief: Implements Laplacian smoothing.
"""

import numba as nb
import numpy as np
from hole_filling_pckg.utils import np_mean_axis_0

from hole_filling_pckg.model import Model


@nb.njit()
def laplacian_smoothing(model: Model, point_ids: np.ndarray, iterations=3):
    for _ in range(iterations):
        smoothed_points = np.empty(shape=(point_ids.shape[0], 3), dtype=np.float64)

        for idx, pt_id in enumerate(point_ids):
            smoothed_points[idx] = np_mean_axis_0(model.points[model.get_point_neighbors(pt_id)])

        model.points[point_ids] = smoothed_points
