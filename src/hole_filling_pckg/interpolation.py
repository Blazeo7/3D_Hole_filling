"""
Filename: interpolation.py
Author: Matúš Moravčík xmorav48
Brief: Implements grid-based and barycentric interpolation methods for scalar field estimation.
"""

import numba as nb
import numpy as np
from .utils import calculate_area
from numba_kdtree import KDTree
from .model import Model
import numba as nb
import numpy as np


@nb.njit
def interpolate(total_area: np.float64, sub_areas: np.ndarray, values: np.ndarray):
    weights = sub_areas / total_area
    return weights @ values


@nb.njit(parallel=True)
def barycentric_interpolation(
    cells: np.ndarray, points: np.ndarray, values: np.ndarray, grid: np.ndarray
) -> np.ndarray:
    epsilon = 1e-10

    grid_size = grid.shape[0]

    for i in nb.prange(len(cells)):
        triangle_point_ids = cells[i]
        trianlge_values = values[triangle_point_ids]
        triangle_vertices = points[triangle_point_ids]
        A, B, C = triangle_vertices

        total_area = calculate_area(A, B, C)

        left = np.min(triangle_vertices[:, 0])
        right = np.max(triangle_vertices[:, 0])
        top = np.max(triangle_vertices[:, 1])
        down = np.min(triangle_vertices[:, 1])

        left_most = np.round(left * grid_size) / grid_size
        right_most = np.round(right * grid_size) / grid_size
        top_most = np.round(top * grid_size) / grid_size
        down_most = np.round(down * grid_size) / grid_size

        step = 1.0 / grid_size

        # Check each grid point
        row = np.arange(left_most + step / 2, right_most, step)
        col = np.arange(down_most + step / 2, top_most, step)

        for k in nb.prange(len(row)):
            for j in nb.prange(len(col)):
                x = row[k]
                y = col[j]
                pt = np.array([x, y])

                # Calculate areas of sub-triangles
                area1 = calculate_area(pt, B, C)
                area2 = calculate_area(A, pt, C)
                area3 = calculate_area(A, B, pt)
                sub_areas = np.array([area1, area2, area3])

                # Check if point is inside the triangle
                is_inside = abs(total_area - sub_areas.sum()) < epsilon

                if is_inside:
                    interpolated_value = interpolate(total_area, sub_areas, trianlge_values)
                    grid[int(y * grid_size), int(x * grid_size)] = interpolated_value

    return grid


@nb.njit
def get_quadrant(ref_point: np.ndarray, point: np.ndarray):
    x, y = ref_point
    x1, y1 = point

    if x > x1:  # left
        if y > y1:  # down
            return 2
        else:  # up
            return 1
    else:  # right
        if y > y1:  # down
            return 3
        else:  # up
            return 0


@nb.njit()
def get_point_bounds(point: np.ndarray, tree: KDTree, points: np.ndarray):
    bounds = np.full(shape=4, fill_value=-1, dtype=np.int32)
    found = 0
    k = 8

    while found != 0b1111:
        _, point_ids, _ = tree.query(point, k)

        for point_id in point_ids.ravel()[k - 8 :]:
            q = get_quadrant(point, points[point_id])

            if bounds[q] == -1:  # the first point in this quadrant
                bounds[q] = point_id
                found |= 1 << q

            if found == 0b1111:
                return bounds

        k += 8

    return bounds


@nb.njit
def interpolate_from_bounds(
    point: np.ndarray, bounds: np.ndarray, points: np.ndarray, values: np.ndarray
):
    weights = np.zeros(4)
    value_sum = 0.0
    total_weight = 0.0

    for i, idx in enumerate(bounds):
        p = points[idx]
        v = values[idx]
        dist = np.linalg.norm(point - p)

        # Avoid division by zero; if point is exactly at a sample location
        if dist < 1e-12:
            return v

        weight = 1.0 / dist
        weights[i] = weight
        value_sum += weight * v
        total_weight += weight

    if total_weight == 0:
        return 0.0  # fallback; shouldn't happen unless all bounds are invalid

    return value_sum / total_weight


@nb.njit
def bilinear_interpolation(model: Model, point_ids, grid_size):
    grid_size = 512
    step = 1.0 / grid_size
    start = step / 2.0

    points = model.uv_coordinates[point_ids]
    values = model.curvature[point_ids]
    tree = KDTree(points)
    interpolated_curvature = np.empty(shape=(grid_size, grid_size), dtype=np.float64)

    for y_idx, y in enumerate(np.arange(start, 1.0, step=step)):
        for x_idx, x in enumerate(np.arange(start, 1.0, step=step)):
            query_point = np.array([x, y])
            bounds = get_point_bounds(query_point, tree, points)
            interpolated_curvature[y_idx][x_idx] = interpolate_from_bounds(
                query_point, bounds, points, values
            )

    return interpolated_curvature
