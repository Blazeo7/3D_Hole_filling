"""
Filename: reconstruction.py
Author: Matúš Moravčík xmorav48
Brief: Handles model reconstruction by updating vertices and normals based on curvature images.
"""

import numpy as np
import numba as nb
from .model import Model
from .curvature import compute_curvature
from .parametrization import parametrize
from .utils import get_pixel_color, get_value_from_color, symmetric_log_scaling


def reconstruct(
    model: Model,
    curvature_img: np.ndarray,
    hole_boundaries: np.ndarray,
    hole_point_ids: np.ndarray,
    curvature_range: float,
    reconstruction_config: dict,
):
    learning_rate = reconstruction_config["shift_factor"]
    curvature_diff_history = []
    best_fit = model.points.copy()
    best_diff = float("inf")
    early_stop = reconstruction_config["early_stop"]
    inner_points = hole_point_ids[~np.isin(hole_point_ids, hole_boundaries)]
    diffs = np.empty(shape=len(inner_points))

    for i in range(1000):
        # Parametrization
        model.uv_coordinates[inner_points] = 0
        parametrize(model, hole_point_ids, hole_boundaries, bounds="custom")
        uv = model.uv_coordinates

        # Curvature
        curvature = compute_curvature(model, inner_points)
        current_curvature = symmetric_log_scaling(curvature)

        # Update vertices
        for inner_pt_id, inner_pt in enumerate(inner_points):
            uv_coord = uv[inner_pt]

            color_expected = get_pixel_color(curvature_img, uv_coord[0], uv_coord[1])
            expected_curvature = get_value_from_color(color_expected, curvature_range)

            diff = expected_curvature - current_curvature[inner_pt_id]

            if abs(diff) <= 0.01:
                diff = 0

            # move along normal vector direction
            model.points[inner_pt] += learning_rate * diff * model.normals[inner_pt]

            diffs[inner_pt_id] = diff

        # Update normals
        model.compute_normals()

        current_diff = np.mean(np.abs(diffs))
        curvature_diff_history.append(current_diff)

        if reconstruction_config["verbose"]:
            print(f"curvature diff: {current_diff}")

        # save best fit
        if best_diff >= current_diff:
            best_fit = model.points.copy()
            early_stop = reconstruction_config["early_stop"]  # reset to defualt
            best_diff = current_diff
        else:
            early_stop -= 1

        if early_stop == 0:
            break

    return best_fit
