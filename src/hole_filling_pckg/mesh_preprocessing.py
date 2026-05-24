"""
Filename: mesh_preprocessing.py
Author: Matúš Moravčík xmorav48
Brief: Provides mesh cleaning and boundary extraction utilities for preprocessing.
"""

import numpy as np
import numba as nb

from .utils import np_all_axis1


@nb.njit()
def remove_cells(cells: np.ndarray, points: np.ndarray):
    return cells[~np_all_axis1(np.isin(cells, points))]


@nb.njit()
def extract_cells(cells: np.ndarray, points: np.ndarray):
    return cells[np_all_axis1(np.isin(cells, points))]


@nb.njit
def get_boundary_edges(triangles: np.ndarray):
    edge_count = dict()

    for i in range(triangles.shape[0]):
        v0, v1, v2 = triangles[i, 0], triangles[i, 1], triangles[i, 2]

        edges = [
            (min(v0, v1), max(v0, v1)),
            (min(v1, v2), max(v1, v2)),
            (min(v2, v0), max(v2, v0)),
        ]

        # Count occurrences
        for edge in edges:
            if edge in edge_count:
                edge_count[edge] += 1
            else:
                edge_count[edge] = 1

    # Extract boundary edges (those appearing only once)
    boundary_edges = []

    for edge, count in edge_count.items():
        if count == 1:
            boundary_edges.append(edge)

    return np.array(boundary_edges)


def get_ordered_holes_boundaries(boundary_edges: np.ndarray):
    ordered_hole_boundaries = list()

    while True:
        if boundary_edges.size == 0:
            break
        ordered_boundaries, is_cycle = order_edges(boundary_edges)

        if is_cycle:
            ordered_hole_boundaries.append(ordered_boundaries)

        boundary_edges = boundary_edges[
            np.all(~np.isin(boundary_edges, ordered_boundaries), axis=1)
        ]

    return ordered_hole_boundaries


def order_edges(edges: np.ndarray):
    n_edges = edges.shape[0]

    if n_edges == 0:
        return np.array([]), False

    if n_edges == 1:
        return np.array(edges[0]), False

    last, curr = edges[0]
    ordered_vertices = np.empty(n_edges, dtype=np.uint32)

    mapping = dict()
    # mapping = nb.typed.Dict.empty(key_type=nb.types.int64, value_type=list_type)
    visited = set()
    visited.add(last)

    # Populate mapping with adjacency list
    for idx in range(n_edges):
        a, b = edges[idx]

        if mapping.get(a) is None:
            mapping[a] = []
        if mapping.get(b) is None:
            mapping[b] = []

        mapping[a].append(b)
        mapping[b].append(a)

    ordered_vertices[0] = last
    ordered_vertices[1] = curr

    longest_cycle = dfs(curr, last, mapping, visited, ordered_vertices, 1)

    if (len(longest_cycle)) == 0:
        return np.array(list(visited)), False
    else:
        return longest_cycle, True


def dfs(vertex, parent, mapping: dict, visited: set, path, depth):
    visited.add(vertex)
    path[depth] = vertex
    longest_path = np.array([])

    for neighbor in mapping[vertex]:
        if parent == neighbor:
            continue

        # If we've found a cycle
        if neighbor in visited:
            idx = depth
            while idx >= 0 and path[idx] != neighbor:
                idx -= 1

            if idx >= 0:  # Ensure we found the neighbor
                cycle_path = path[idx : depth + 1]
                if len(cycle_path) > len(longest_path):
                    longest_path = cycle_path.copy()
            continue

        found_path = dfs(neighbor, vertex, mapping, visited, path, depth + 1)

        if len(longest_path) < len(found_path):
            longest_path = found_path

    return longest_path
