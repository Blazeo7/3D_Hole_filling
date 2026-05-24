"""
Filename: parametrization.py
Author: Matúš Moravčík xmorav48
Brief: Performs surface parametrization using boundary mappings and mean value coordinates.
"""

from scipy import sparse
import numpy as np
import numba as nb

from .model import Model
from .utils import get_tangent_plane_basis, compute_norms


@nb.njit()
def uniform_mapping(n_points: np.uint32) -> np.ndarray:
    uv_boundary_coordinates = np.empty(shape=(n_points, 2), dtype=np.float64)

    n1 = n_points // 4
    n2 = (n_points - n1) // 3
    n3 = (n_points - n1 - n2) // 2
    n4 = n_points - n1 - n2 - n3

    uv_boundary_coordinates[:n1, 0] = np.arange(n1) / n1
    uv_boundary_coordinates[:n1, 1] = 0

    uv_boundary_coordinates[n1 : n1 + n2, 0] = 1
    uv_boundary_coordinates[n1 : n1 + n2, 1] = np.arange(n2) / n2

    uv_boundary_coordinates[n1 + n2 : n1 + n2 + n3, 0] = 1 - np.arange(n3) / n3
    uv_boundary_coordinates[n1 + n2 : n1 + n2 + n3, 1] = 1

    uv_boundary_coordinates[n1 + n2 + n3 :, 0] = 0
    uv_boundary_coordinates[n1 + n2 + n3 :, 1] = 1 - np.arange(n4) / n4

    return uv_boundary_coordinates


@nb.njit()
def arc_length_mapping(boundaries: np.ndarray) -> np.ndarray:
    n_points = boundaries.shape[0]
    uv_boundary_coordinates = np.zeros(shape=(n_points, 2), dtype=np.float64)

    edges = np.hstack(
        (
            compute_norms(boundaries[:-1] - boundaries[1:]),
            compute_norms((boundaries[0] - boundaries[-1]).reshape(1, -1)),
        )
    )

    perimeter = np.sum(edges)
    cumulative_length = 0.0

    for i in range(1, n_points):
        cumulative_length += edges[i - 1] / perimeter
        # Map to a square [0,1]×[0,1] parameter space
        t = cumulative_length
        if t < 0.25:
            # Bottom edge: (t*4, 0)
            uv_boundary_coordinates[i, 0] = t * 4
            uv_boundary_coordinates[i, 1] = 0.0
        elif t < 0.5:
            # Right edge: (1, (t-0.25)*4)
            uv_boundary_coordinates[i, 0] = 1.0
            uv_boundary_coordinates[i, 1] = (t - 0.25) * 4
        elif t < 0.75:
            # Top edge: (1-(t-0.5)*4, 1)
            uv_boundary_coordinates[i, 0] = 1.0 - (t - 0.5) * 4
            uv_boundary_coordinates[i, 1] = 1.0
        else:
            # Left edge: (0, 1-(t-0.75)*4)
            uv_boundary_coordinates[i, 0] = 0.0
            uv_boundary_coordinates[i, 1] = 1.0 - (t - 0.75) * 4

    return uv_boundary_coordinates

@nb.njit()
def populate_relation_matrix(
    model: Model, point_ids: np.ndarray, boundary_indices: np.ndarray, data, indices, indptr
):
    n_points = point_ids.shape[0]
    index = 0
    indptr[0] = 0

    for pt_id in range(n_points):
        model_point_id = point_ids[pt_id]

        # boundary point
        if np.isin(model_point_id, boundary_indices):
            indices[index] = pt_id
            data[index] = 1
            index += 1
            indptr[pt_id + 1] = index
            continue

        neighbor_points = model.get_point_neighbors(model_point_id)

        # if not np.all(np.isin(neighbor_points, point_ids)):
        #     print(pt_id)

        angles = get_adj_pts_angles(model, model_point_id)

        # Sort neighbor_points by the angles
        sorted_angles = np.empty(angles.shape[0] + 1, dtype=np.uint8)
        sorted_angles[1:] = np.argsort(angles)
        sorted_angles[0] = sorted_angles[-1]
        sorted_neighbors_indices = neighbor_points[sorted_angles]
        sorted_neighbors = model.points[sorted_neighbors_indices]

        v0 = model.points[model_point_id]
        lambda_i = mean_value_coordinates(v0, sorted_neighbors)
        relative_neigh_ids = np.searchsorted(point_ids, sorted_neighbors_indices[:-1])

        indices[index] = pt_id
        data[index] = 1
        index += 1

        for i, neigh_id in enumerate(relative_neigh_ids):
            indices[index] = neigh_id
            data[index] = -lambda_i[i]
            index += 1
            indptr[pt_id + 1] = index


@nb.njit()
def get_adj_pts_angles(model: Model, point_id: int) -> np.ndarray:
    v0 = model.points[point_id]
    v0_n = model.normals[point_id]

    tan_plane = get_tangent_plane_basis(v0_n)

    vi = model.points[model.get_point_neighbors(point_id)]
    v0_vi = vi - v0
    proj_v0_vi = v0_vi @ tan_plane.T

    proj_v0_vi_on_T2 = proj_v0_vi[:, 1]
    proj_v0_vi_on_T1 = proj_v0_vi[:, 0]

    angles = np.arctan2(proj_v0_vi_on_T2, proj_v0_vi_on_T1)
    angles[angles < 0] += 2 * np.pi

    return angles


@nb.njit()
def mean_value_coordinates(v0: np.ndarray, sorted_neighbors: np.ndarray):
    # Precompute vectors and their norms
    vectors = sorted_neighbors - v0
    norms = compute_norms(vectors)

    # Precompute dot products and angles
    dot_products = np.sum(vectors[:-1] * vectors[1:], axis=1)
    angles = np.arccos(dot_products / (norms[:-1] * norms[1:]))

    # Extend angles to make alpha_i cyclic
    alpha_i = np.append(angles, angles[0])

    # Precompute tangents
    tan_half_alpha = np.tan(alpha_i / 2)

    # Compute weights (wi)
    wi = (tan_half_alpha[1:] + tan_half_alpha[:-1]) / norms[1:]

    # Normalize weights to get mean value coordinates (lambda_i)
    lambda_i = wi / np.sum(wi)

    return lambda_i


def parametrize(
    model: Model, point_ids: np.ndarray, ordered_boundary_indices: np.ndarray, bounds="square"
):
    n_points = point_ids.shape[0]

    if bounds == "square":  # bind to unit square
        # boundary_uv_coords = arc_length_mapping(model.points[ordered_boundary_indices])
        boundary_points_length = ordered_boundary_indices.shape[0]
        boundary_uv_coords = uniform_mapping(boundary_points_length)
        model.uv_coordinates[point_ids] = 0
        model.uv_coordinates[ordered_boundary_indices] = boundary_uv_coords

    data = np.empty(shape=n_points * 30)
    indices = np.empty(shape=n_points * 30, dtype=np.uint32)
    indptr = np.empty(shape=n_points + 1, dtype=np.uint32)

    populate_relation_matrix(model, point_ids, ordered_boundary_indices, data, indices, indptr)

    uv = model.uv_coordinates[point_ids]

    U = uv[:, 0]
    V = uv[:, 1]

    A = sparse.csr_matrix((data, indices, indptr), shape=(n_points, n_points))

    u = sparse.linalg.spsolve(A, U)
    v = sparse.linalg.spsolve(A, V)

    model.uv_coordinates[point_ids] = np.c_[u, v]
    