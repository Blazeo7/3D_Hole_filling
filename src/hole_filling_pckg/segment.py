"""
Filename: segment.py
Author: Matúš Moravčík xmorav48
Brief: Handles segment extraction and management of 3D model segments.
"""

from .model import Model, ModelType
import numpy as np
import numba as nb
from numba.experimental import jitclass
from .utils import np_all_axis1

from hole_filling_pckg.model import Model
from hole_filling_pckg.priority_queue import Entry, PriorityQueue
from hole_filling_pckg.utils import compute_norms, np_all_axis1


spec = [
    ("model", ModelType),
    ("id", nb.uint8),
    ("point_ids", nb.uint32[:]),
    ("cells", nb.int64[:]),
    ("n_points", nb.int64),
]


@nb.njit
def extract_segment(model: Model, hole_points, segment_area: float):
    segment_points = np.zeros(shape=model.n_points, dtype=np.bool_)
    visited = np.zeros(model.n_points, dtype=np.uint8)
    points = model.points
    pq = PriorityQueue()
    max_geodesic_dist = np.sqrt(segment_area / np.pi)

    def expand(point_id, geodesic_dist):
        neighbors = model.get_point_neighbors(point_id)

        for neighbor in neighbors:
            if not visited[neighbor]:
                edge_length = compute_norms((points[neighbor] - points[point_id]).reshape(1, -1))
                pq.push(Entry(edge_length + geodesic_dist, (neighbor, 0)))

    # Add initial hole points to priority queue
    for point_id in hole_points:
        segment_points[point_id] = True
        visited[point_id] = True

    for point_id in hole_points:
        expand(point_id, 0.0)

    while not pq.is_empty():
        top = pq.pop()
        point_id, _ = top.item
        geodesic_dist = top.priority

        if geodesic_dist > max_geodesic_dist:
            break

        if visited[point_id] == True:
            continue

        visited[point_id] = True

        segment_points[point_id] = True
        segment_area += 1

        expand(point_id, geodesic_dist)

    return segment_points


@jitclass(spec)
class Segment:
    def __init__(self, parent_model: Model, segment_id: np.uint8, point_ids: np.ndarray):
        self.model = parent_model
        self.id = segment_id
        self.point_ids = point_ids
        self.cells = self._get_cell_indices()
        self.n_points = self.point_ids.shape[0]

    def set_curvature(self, curvature, point_id):
        self.model.curvature[point_id] = curvature

    def set_uv_coordinates(self, uv_coord, point_id):
        self.model.uv_coordinates[point_id] = uv_coord

    def clear_uv_coordinates(self):
        self.model.uv_coordinates[self.point_ids] = np.zeros(shape=(self.n_points, 2))

    def get_point_neighbors(self, point_id: np.uint32):
        return self.model.get_point_neighbors(point_id)

    def get_curvature(self):
        return self.model.curvature[self.point_ids]

    def get_points(self, index) -> np.ndarray:
        return self.model.points[index]

    def get_normals(self, index) -> np.ndarray:
        return self.model.normals[index]

    def get_cells(self, index) -> np.ndarray:
        return self.model.cells[index]

    def get_all_cells(self) -> np.ndarray:
        return self.model.cells[self.cells]

    def get_all_points(self) -> np.ndarray:
        return self.model.points[self.point_ids]

    def _get_cell_indices(self) -> np.ndarray:
        segment_cell_ids = np.flatnonzero(np_all_axis1(np.isin(self.model.cells, self.point_ids)))
        # remove points that are not part of any triangle
        self.point_ids = self.point_ids[np.isin(self.point_ids, self.model.cells[segment_cell_ids])]
        return segment_cell_ids

    def get_uv_coordinates(self) -> np.ndarray:
        return self.model.uv_coordinates[self.point_ids]
