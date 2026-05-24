"""
Filename: model.py
Author: Matúš Moravčík xmorav48
Brief: Defines the Model class and related operations for 3D mesh manipulation.
"""

import pyvista as pv
import numpy as np
import numba as nb
from numba.experimental import jitclass
from .utils import normalize_vectors
from .mesh_preprocessing import remove_cells
import os

ModelType = nb.deferred_type()

spec = [
    ("points", nb.float64[:, :]),
    ("cells", nb.uint32[:, :]),
    ("normals", nb.float64[:, :]),
    ("n_points", nb.int32),
    ("n_cells", nb.int32),
    ("flat_neighbors", nb.optional(nb.uint32[:])),
    ("neighbor_start_idx", nb.optional(nb.uint32[:])),
    ("uv_coordinates", nb.float64[:, :]),
    ("curvature", nb.float64[:]),
]


@jitclass(spec)
class Model:
    def __init__(self, points: np.ndarray, cells: np.ndarray, normals: np.ndarray):
        self.points = points
        self.cells = cells
        self.normals = normals
        self.n_points = self.points.shape[0]
        self.n_cells = self.cells.shape[0]
        self.flat_neighbors = None
        self.neighbor_start_idx = None

        self.uv_coordinates = np.zeros(shape=(self.n_points, 2), dtype=np.float64)
        self.curvature = np.zeros(shape=self.n_points, dtype=np.float64)

    def compute_neighborhood(self):
        max_neighbors = 80
        cell_neighbors = np.empty((self.n_points, max_neighbors), dtype=np.uint32)
        counts = np.zeros(self.n_points, dtype=np.uint32)  # Store neighbor counts per point

        for i in range(self.cells.shape[0]):
            a, b, c = self.cells[i, 0], self.cells[i, 1], self.cells[i, 2]  # Triangle vertices

            # Add each vertex as a neighbor to the other two
            for p1, p2 in [(a, b), (b, c), (c, a)]:
                pos = counts[p1]  # Current count for p1
                cell_neighbors[p1, pos] = p2
                counts[p1] += 1

                pos = counts[p2]  # Current count for p2
                cell_neighbors[p2, pos] = p1
                counts[p2] += 1

        # Compute total neighbors and flatten into a 1D array
        total_neighbors = np.sum(counts)
        flat_neighbors = np.empty(total_neighbors, dtype=np.uint32)
        neighbor_start_idx = np.empty(self.n_points + 1, dtype=np.uint32)

        pos = 0
        for poi in range(self.n_points):
            unique_neighs = np.unique(cell_neighbors[poi, : counts[poi]])  # Remove duplicates
            flat_neighbors[pos : pos + len(unique_neighs)] = unique_neighs  # Store in flat array
            neighbor_start_idx[poi] = pos  # Mark start index
            pos += len(unique_neighs)

        neighbor_start_idx[self.n_points] = pos  # Last index

        self.flat_neighbors = flat_neighbors[:pos]
        self.neighbor_start_idx = neighbor_start_idx

    def resize(self):
        max_bounds = np.empty(3, dtype=np.float64)
        min_bounds = np.empty(3, dtype=np.float64)

        for i in range(3):
            max_bounds[i] = np.max(self.points[:, i])
            min_bounds[i] = np.min(self.points[:, i])

        ranges = max_bounds - min_bounds
        max_range = max(ranges)

        scaling_factor = 1.0 / max_range
        self.points -= min_bounds
        self.points *= scaling_factor

    def get_point_neighbors(self, poi):
        # retrieve precomputed result
        if self.flat_neighbors is not None:
            return self.flat_neighbors[
                self.neighbor_start_idx[poi] : self.neighbor_start_idx[poi + 1]
            ]

        # compute point neighbors
        max_neighbors = 30
        neighbors = np.empty(max_neighbors, dtype=np.uint32)
        count = 0

        # Iterate over all cells
        for i in range(self.cells.shape[0]):
            for j in range(3):
                if self.cells[i, j] == poi:
                    for k in range(3):
                        if self.cells[i, k] != poi:
                            neighbors[count] = self.cells[i, k]
                            count += 1

        return np.unique(neighbors[:count])

    def compute_normals(self, inplace=True):
        normal_contrib = np.zeros(shape=self.n_points, dtype=np.uint8)
        normals = np.zeros(shape=(self.n_points, 3), dtype=np.float64)

        p0 = self.points[self.cells[:, 0]]
        p1 = self.points[self.cells[:, 1]]
        p2 = self.points[self.cells[:, 2]]

        e1 = p1 - p0
        e2 = p2 - p0
        cells_normals = normalize_vectors(np.cross(e1, e2))

        for cell_idx, cell in enumerate(self.cells):
            for i in range(3):
                point_id = cell[i]
                normals[point_id] += cells_normals[cell_idx]
                normal_contrib[point_id] += 1

        if inplace:
            self.normals = normals / normal_contrib[:, None]

        return normalize_vectors(normals / normal_contrib[:, None])

    def merge(self, other: "Model", shared_points: np.ndarray):
        shared = shared_points[np.flatnonzero(shared_points >= 0)]

        n_shared = shared.shape[0]
        n_points = self.n_points + other.n_points - n_shared

        points = np.empty(shape=(n_points, 3), dtype=np.float64)
        normals = np.empty(shape=(n_points, 3), dtype=np.float64)
        uv_coordinates = np.zeros(shape=(n_points, 2), dtype=np.float64)
        curvature = np.zeros(shape=n_points, dtype=np.float64)
        cells = np.empty(shape=(self.n_cells + other.n_cells, 3), dtype=np.uint32)

        # 'self' attributes
        points[: self.n_points] = self.points
        normals[: self.n_points] = self.normals
        cells[: self.n_cells] = self.cells
        uv_coordinates[: self.n_points] = self.uv_coordinates
        curvature[: self.n_points] = self.curvature

        # 'other' attributes
        new_point_id = self.n_points

        for cell_idx, cell in enumerate(other.cells):
            for i, pt in enumerate(cell):
                # first point encounter
                if shared_points[pt] == -1:
                    shared_points[pt] = new_point_id

                    # save 'other' point and normal
                    points[new_point_id] = other.points[pt]
                    normals[new_point_id] = other.normals[pt]

                    new_point_id += 1

                cells[self.n_cells + cell_idx, i] = shared_points[pt]

        self.points = points
        self.cells = cells
        self.normals = normals
        self.curvature = curvature
        self.uv_coordinates = uv_coordinates
        self.n_points = len(points)
        self.n_cells = len(cells)

    def remove(self, point_ids):
        cells = remove_cells(self.cells, point_ids)
        remaining_point_ids = np.unique(cells)

        points = self.points[remaining_point_ids]
        normals = self.normals[remaining_point_ids]

        # update cell indices
        mapping = np.empty(shape=self.n_points, dtype=np.uint32)
        mapping[remaining_point_ids] = np.arange(remaining_point_ids.shape[0], dtype=np.uint32)

        # Manual mapping instead of mapping[cells]
        new_cells = np.empty_like(cells)
        for i in range(cells.shape[0]):
            for j in range(cells.shape[1]):
                new_cells[i, j] = mapping[cells[i, j]]

        return Model(points, new_cells, normals)

    def flip_normals(self):
        for i in range(self.n_cells):
            temp = self.cells[i, 0]
            self.cells[i, 0] = self.cells[i, 1]
            self.cells[i, 1] = temp

        self.normals = -self.normals


ModelType.define(Model.class_type.instance_type)
