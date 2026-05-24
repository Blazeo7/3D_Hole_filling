"""
Filename: hole_generator.py
Author: Matúš Moravčík xmorav48
Brief: Handles generation holes and their masks. 
"""

import numba as nb
import numpy as np

from hole_filling_pckg.model import Model
from .utils import compute_norms
from scipy.interpolate import griddata

def generate_hole_mask(points: np.ndarray, mask: np.ndarray, grid_size: int):
    x_points = points[:, 0]
    y_points = points[:, 1]

    x_grid = np.linspace(0, 1, grid_size)
    y_grid = np.linspace(0, 1, grid_size)
    x_mesh, y_mesh = np.meshgrid(x_grid, y_grid)

    r_grid = griddata((x_points, y_points), mask, (x_mesh, y_mesh), method="linear")

    binary_mask = (r_grid > 0.5).astype(np.uint8)
    return binary_mask


@nb.njit()
def closest_point(target_point, points):
    distances = compute_norms(points - target_point)
    closest_index = np.argmin(distances)
    return closest_index


@nb.njit()
def normals_distribution_2D(mean, std, random_seed):
    np.random.seed(random_seed)  # Seed the generator

    u1 = np.random.rand()
    u2 = np.random.rand()

    # Box-Muller transform to get standard normal values
    z0 = np.sqrt(-2.0 * np.log(u1)) * np.cos(2 * np.pi * u2)
    z1 = np.sqrt(-2.0 * np.log(u1)) * np.sin(2 * np.pi * u2)

    x = z0 * std + mean
    y = z1 * std + mean

    return np.array([x, y])


@nb.njit()
def generate_hole_center(points: np.ndarray, mean, std, random_seed):
    hole_center = normals_distribution_2D(mean, std, random_seed)
    hole_center_point_id = closest_point(hole_center, points)
    return hole_center_point_id


@nb.njit()
def generate_hole_in_param(model: Model, point_ids: np.ndarray, mask: np.ndarray, random_seed=42):
    points = model.uv_coordinates[point_ids]
    hole_size = np.random.rand() / 20 + 0.05
    hole_size = int(points.shape[0] * hole_size)

    frontier = np.empty(shape=hole_size + 100, dtype=np.uint32)
    start = 0
    end = 0

    center_point_id = generate_hole_center(points, 0.5, 0.1, random_seed)
    hole_center_point_id = point_ids[center_point_id]

    frontier[end] = hole_center_point_id
    mask[hole_center_point_id] = 0
    end += 1

    while end < hole_size:
        point_id = frontier[start]
        start += 1

        for adj_point_id in model.get_point_neighbors(point_id):
            if mask[adj_point_id] == 1:
                frontier[end] = adj_point_id
                mask[adj_point_id] = 0
                end += 1

    hole_boundaries_point_indices = frontier[start:end]
    hole_point_ids = frontier[:start]

    return hole_boundaries_point_indices, hole_point_ids
