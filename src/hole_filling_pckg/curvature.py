"""
Filename: curvature.py
Author: Matúš Moravčík xmorav48
Brief: Computes model curvature.
"""

import numpy as np
import numba as nb

from .model import Model, ModelType
from .utils import compute_norms


@nb.njit(nb.types.float64[:](nb.types.float64[:]))
def phi(x: np.ndarray):
    return np.where(x >= 1, np.zeros(shape=x.shape, dtype=np.float64), (1 - x**2) ** 4)


@nb.njit(nb.float64(nb.float64[:], nb.float64[:, :], nb.float64[:], nb.float64[:, :]))
def apss_without_normals(p0, pi, n0, ni):
    dist_pi_p0 = compute_norms(pi - p0)
    wi = phi(dist_pi_p0)

    # Calculate weighted averages
    w_norm = wi / (np.sum(wi, dtype=np.float64) + 1e-6)
    w_p = np.sum(wi[:, np.newaxis] * pi, axis=0, dtype=np.float64)
    w_n = np.sum(wi[:, np.newaxis] * ni, axis=0, dtype=np.float64)
    w_p_norm = np.sum(w_norm[:, np.newaxis] * pi, axis=0, dtype=np.float64)
    w_n_norm = np.sum(w_norm[:, np.newaxis] * ni, axis=0, dtype=np.float64)

    w_pT_p = 0.0
    w_pT_n = 0.0
    w_pT_p_norm = 0.0

    for i in range(len(pi)):
        w_pT_p += wi[i] * (pi[i] @ pi[i])
        w_pT_n += wi[i] * (pi[i] @ ni[i])
        w_pT_p_norm += w_norm[i] * (pi[i] @ pi[i])

        # Compute u4 according to the formula
    numerator_u4 = w_pT_n - w_p_norm @ w_n
    denominator_u4 = w_pT_p - w_p_norm @ w_p + 1e-6
    u4 = numerator_u4 / (2 * denominator_u4) + 1e-6

    u123 = w_n_norm - 2 * u4 * w_p_norm
    u0 = -u123 @ w_p_norm - u4 * w_pT_p_norm

    center = -(1 / (2 * u4)) * u123
    radius = np.sqrt(center @ center - (u0 / u4)) + 1e-6

    curvature = 1.0 / radius
    sign = (p0 - center) @ n0
    curvature = -curvature if sign < 0 else curvature

    return curvature


# @nb.njit(nb.float64[:](ModelType, nb.uint32[:]), parallel=True)
def compute_curvature(model: Model, point_inidces: np.ndarray):
    n_points = point_inidces.shape[0]
    curvatures = np.empty(shape=n_points, dtype=np.float64)

    for pt_idx in nb.prange(n_points):
        model_point_id = point_inidces[pt_idx]
        p0 = model.points[model_point_id]
        p0_neighbor_indices = model.get_point_neighbors(model_point_id)
        pi = model.points[p0_neighbor_indices]

        n0 = model.normals[model_point_id]
        ni = model.normals[p0_neighbor_indices]

        curvatures[pt_idx] = apss_without_normals(p0, pi, n0, ni)

    return curvatures
