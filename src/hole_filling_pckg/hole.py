"""
Filename: hole.py
Author: Matúš Moravčík xmorav48
Brief: Represents and refines 3D mesh holes using subdivision and edge relaxation.
"""

import numba as nb
import numpy as np

from hole_filling_pckg.model import Model
from .utils import compute_norms, circumcenter_3D


from numba.experimental import jitclass

spec = [
    ("points", nb.types.ListType(nb.types.float64[:])),
    ("cells", nb.types.ListType(nb.types.uint32[:])),
    ("scale_attributes", nb.types.ListType(nb.types.float64)),
]


# @jitclass(spec)
class Hole:
    def __init__(self, boundaries: np.ndarray, cells: np.ndarray, scale_attributes: np.ndarray):
        self.points = nb.typed.List(boundaries)
        self.cells = nb.typed.List(cells)
        self.scale_attributes = nb.typed.List(scale_attributes)

        self.points = list(boundaries)
        self.cells = list(cells)
        self.scale_attributes = list(scale_attributes)

    def refine(self, alpha):
        while True:
            n_points_before_split = len(self.points)

            self.subdivision(alpha)

            if n_points_before_split == len(self.points):
                break

            self.relax_edges()

    def subdivision(self, alpha: np.float64):
        for i in range(len(self.cells)):
            self.try_split_cell(i, alpha)

    def relax_edges(self):
        while True:
            edge_swapped = False

            for i in range(len(self.cells)):
                if self.relax_edge(i):
                    edge_swapped = True

            if edge_swapped:
                break

    def try_split_cell(self, cell_id: np.ndarray, alpha: np.float64):
        n_points = len(self.points)
        cell = self.cells[cell_id]

        cell_points = np.empty(shape=(3, 3), dtype=np.float64)
        for i in range(3):
            cell_points[i] = self.points[cell[i]]

        cell_scale_attributes = np.empty(shape=3, dtype=np.float64)
        for i in range(3):
            cell_scale_attributes[i] = self.scale_attributes[cell[i]]

        vc = np.sum(cell_points, axis=0) / cell_points.shape[0]
        sigma_vc = np.mean(cell_scale_attributes)

        vc_vm = compute_norms(vc - cell_points)
        alpha_vc_vm = alpha * vc_vm

        if np.all(alpha_vc_vm > sigma_vc) and np.all(alpha_vc_vm > cell_scale_attributes):
            n_points = len(self.points)
            self.points.append(vc)
            self.scale_attributes.append(sigma_vc)

            # add 2 more
            self.cells.append(np.array([cell[0], cell[1], n_points], dtype=np.uint32))
            self.cells.append(np.array([cell[1], cell[2], n_points], dtype=np.uint32))

            # replace cell
            self.cells[cell_id] = np.array([cell[2], cell[0], n_points], dtype=np.uint32)

    def relax_edge(self, cell_id) -> bool:
        cell = self.cells[cell_id]

        cell_points = np.array(self.points)

        cell_points = np.empty(shape=(3, 3), dtype=np.float64)
        for i in range(3):
            cell_points[i] = self.points[cell[i]]

        offset = cell_id + 1

        cells = np.empty(shape=(len(self.cells) - offset, 3), dtype=np.uint32)
        for i in range(offset, len(self.cells)):
            cells[i - offset] = self.cells[i]

        center = circumcenter_3D(cell_points)
        radius = np.linalg.norm(cell_points[0] - center)

        for edge in np.array([[0, 1], [1, 2], [2, 0]]):
            # common_counts = np.sum(np.isin(np.array(self.cells)[offset:], cell[edge]), axis=1)
            edge_points = np.array([cell[edge[0]], cell[edge[1]]])
            common_counts = np.sum(np.isin(cells, edge_points), axis=1)
            neighbors = np.flatnonzero(common_counts == 2)

            if len(neighbors) == 0:
                continue

            neighbor_idx: int = offset + neighbors[0]
            neighbor = self.cells[neighbor_idx]

            if len(np.setdiff1d(neighbor, cell)) == 0:
                print(cell)
                print(neighbor)
                continue
                # raise Exception()

            if len(np.setdiff1d(cell, neighbor)) == 0:
                print(cell)
                print(neighbor)
                # return Exception()
                continue

            v = np.setdiff1d(neighbor, cell)[0]
            T = np.setdiff1d(cell, neighbor)[0]

            edge_vertices = cell[edge]

            if np.linalg.norm(self.points[v] - center) < radius:
                self.cells[cell_id] = np.array([T, edge_vertices[0], v])
                self.cells[neighbor_idx] = np.array([v, edge_vertices[1], T])
                return True

        return False

    def get_cells(self):
        return np.array(self.cells, dtype=np.uint32)

    def get_points(self):
        return np.array(self.points, dtype=np.float64)


@nb.njit()
def compute_scale_attribute(model: Model, point_id) -> np.float64:
    neigh = model.get_point_neighbors(point_id)
    edge = model.points[point_id] - model.points[neigh]
    return np.median(compute_norms(edge))


@nb.njit(parallel=True)
def get_scale_attributes(model: Model, hole_boundaries_point_indices: np.ndarray) -> np.ndarray:
    n_boundary_points = hole_boundaries_point_indices.shape[0]
    scale_attributes = np.empty(shape=n_boundary_points, dtype=np.float64)

    for i in nb.prange(n_boundary_points):
        point_id = hole_boundaries_point_indices[i]
        scale_attributes[i] = compute_scale_attribute(model, point_id)

    return scale_attributes
