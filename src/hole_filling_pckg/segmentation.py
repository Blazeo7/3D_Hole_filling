"""
Filename: segmentation.py
Author: Matúš Moravčík xmorav48
Brief: Manages the segmentation of a 3D model into multiple regions.
"""

import numpy as np
import numba as nb
from numba.experimental import jitclass
from .model import Model, ModelType
from .segment import Segment
from .priority_queue import PriorityQueue, Entry
from .utils import compute_norms

spec = [
    ("model", ModelType),
    ("segment_count", nb.uint8),
    ("point_segments", nb.optional(nb.uint8[:])),
]


@jitclass(spec)
class Segmentation:
    def __init__(self, model: Model, segment_count: np.uint8):
        self.model = model
        self.segment_count = segment_count
        self.point_segments = None

    def farthest_point_sampling(self, random_seed=42):
        np.random.seed(random_seed)
        first_sample_idx = np.random.randint(0, self.model.n_points)
        sampled_indices = [first_sample_idx]
        min_distances = np.full(self.model.n_points, np.inf)

        for _ in range(self.segment_count - 1):
            current_point = self.model.points[sampled_indices[-1]]

            dist_to_current_point = compute_norms(self.model.points - current_point)
            min_distances = np.minimum(min_distances, dist_to_current_point)
            farthest_point_idx = np.argmax(min_distances)
            sampled_indices.append(farthest_point_idx)

        return np.array(sampled_indices)

    def run_geodesic(self, size=1.0, strategy="fss", segment_center_indices=None, random_seed=42):
        segmentation_range = int(self.model.n_points * size)

        if strategy == "random":
            np.random.seed(random_seed)
            segment_center_indices = np.random.choice(
                self.model.n_points, self.segment_count, replace=False
            )
        elif strategy == "fss":
            segment_center_indices = self.farthest_point_sampling(random_seed)

        cnt = 0

        self.point_segments = np.zeros(shape=self.model.n_points, dtype=np.uint8)
        visited = np.zeros(self.model.n_points, dtype=np.uint8)
        pq = PriorityQueue()

        for segment_id, center_id in enumerate(segment_center_indices):
            pq.push(Entry(0.0, (center_id, segment_id + 1)))

        while not pq.is_empty() and cnt < segmentation_range:
            top = pq.pop()
            point_id, segment_id = top.item
            geodesic_dist = top.priority

            if visited[point_id] == True:
                continue

            cnt += 1

            visited[point_id] = True
            self.point_segments[point_id] = segment_id

            neighbors = self.model.get_point_neighbors(point_id)
            points = self.model.points

            for neighbor in neighbors:
                if visited[neighbor] == False:
                    edge_length = compute_norms(
                        (points[neighbor] - points[point_id]).reshape(1, -1)
                    )
                    pq.push(Entry(edge_length + geodesic_dist, (neighbor, segment_id)))

    def run_naive(self):
        segment_center_indices = self.farthest_point_sampling()

        segment_ids = np.empty(shape=self.model.n_points, dtype=np.uint8)
        frontier = np.empty((self.model.n_points, 2), dtype=np.uint32)  # (point idx, segment idx)
        visited = np.zeros(self.model.n_points, dtype=np.uint8)  # 1 - visited, 0 non-visited
        frontier_end_ptr: np.uint32 = 0
        frontier_start_ptr: np.uint32 = 0

        def expand(point_id, segment_id: np.uint8):
            nonlocal frontier_end_ptr

            frontier[frontier_end_ptr] = [point_id, segment_id]
            frontier_end_ptr += 1

            visited[point_id] = 1
            segment_ids[point_id] = segment_id

        for segment_id, center_id in enumerate(segment_center_indices):
            expand(center_id, np.uint8(segment_id))

        while frontier_start_ptr < frontier_end_ptr:
            (point_id, segment_id) = frontier[frontier_start_ptr]
            frontier_start_ptr += 1

            for adj_point_id in self.model.get_point_neighbors(point_id):
                # non-visited point
                if visited[adj_point_id] == 0:
                    expand(adj_point_id, segment_id)

        self.point_segments = segment_ids

    def get_all_segment_points(self):
        return np.flatnonzero(self.point_segments != 0)

    def get_segment(self, segment_id):
        if self.point_segments is None:
            raise Exception("Run segmentation at first")

        segment_point_ids = np.flatnonzero(self.point_segments == segment_id + 1).astype(np.uint32)
        return Segment(self.model, segment_id + 1, segment_point_ids)
