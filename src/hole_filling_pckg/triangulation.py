"""
Filename: triangulation.py
Author: Matúš Moravčík xmorav48
Brief: Handles triangulation of 3D holes.
"""

import numba as nb
import numpy as np
from scipy.spatial import Delaunay
from typing import List, Tuple, Any

from hole_filling_pckg.hole import Hole, get_scale_attributes
from hole_filling_pckg.model import Model

def traingulate(model: Model, ordered_hole_boundaries: list) -> list[Hole]:
    holes = list()

    for hole_boundaries in ordered_hole_boundaries:
        relative_hole_cells = triangulate_hole(model.points[hole_boundaries])
        scale_attributes = get_scale_attributes(model, hole_boundaries)

        hole = Hole(model.points[hole_boundaries], relative_hole_cells, scale_attributes)
        holes.append(hole)
        
    return holes

def constrained_delaunay_triangulation(points: np.ndarray, boundary_edges=None):
    """
    Create a constrained Delaunay triangulation where specified edges must be preserved.
    
    Parameters:
        points (numpy.ndarray): Points to triangulate [n x 2]
        boundary_edges (numpy.ndarray, optional): Edge indices that must be preserved [m x 2]
        
    Returns:
        numpy.ndarray: Triangle indices that form a valid constrained triangulation
    """
    # Create initial Delaunay triangulation
    tri = Delaunay(points)
    
    # If no boundary edges specified, assume the points form a closed polygon
    if boundary_edges is None:
        n = len(points)
        boundary_edges = np.array([(i, (i + 1) % n) for i in range(n)])
    
    # Extract all edges from the triangulation
    edges = extract_edges_from_triangles(tri.simplices)
    
    # Filter triangles to enforce constraints
    valid_triangles = enforce_edge_constraints(points, tri.simplices, boundary_edges)
    
    return valid_triangles

@nb.njit
def extract_edges_from_triangles(triangles):
    """Extract all edges from triangles."""
    num_triangles = triangles.shape[0]
    edges = np.empty((num_triangles * 3, 2), dtype=np.uint32)
    
    for i in range(num_triangles):
        # Get vertices of the triangle
        v0, v1, v2 = triangles[i]
        
        # Add edges, ensuring smaller index is first
        edges[i*3] = np.array([min(v0, v1), max(v0, v1)], dtype=np.uint32)
        edges[i*3+1] = np.array([min(v1, v2), max(v1, v2)], dtype=np.uint32)
        edges[i*3+2] = np.array([min(v2, v0), max(v2, v0)], dtype=np.uint32)
    
    return edges

# @nb.njit
def do_edges_intersect(p1, p2, p3, p4):
    """
    Check if edge p1-p2 intersects with edge p3-p4.
    
    Parameters:
        p1, p2, p3, p4: Points as [x, y]
        
    Returns:
        bool: True if edges intersect, False otherwise
    """
    # Create line segments
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
    
    # Return true if line segments AB and CD intersect
    return ccw(p1, p3, p4) != ccw(p2, p3, p4) and ccw(p1, p2, p3) != ccw(p1, p2, p4)

# @nb.njit
def enforce_edge_constraints(points, triangles, boundary_edges):
    """
    Filter triangles to enforce edge constraints.
    
    Parameters:
        points (numpy.ndarray): Points [n x 2]
        triangles (numpy.ndarray): Triangles [m x 3]
        boundary_edges (numpy.ndarray): Constrained edges [k x 2]
        
    Returns:
        numpy.ndarray: Valid triangles
    """
    valid_triangles = np.empty_like(triangles)
    count = 0
    
    for i in range(triangles.shape[0]):
        triangle = triangles[i]
        v0, v1, v2 = triangle
        
        # Create edges for this triangle
        tri_edges = np.array([
            [min(v0, v1), max(v0, v1)],
            [min(v1, v2), max(v1, v2)],
            [min(v2, v0), max(v2, v0)]
        ])
        
        # Check if this triangle has any edge that crosses a boundary edge
        valid = True
        
        for e1 in range(3):
            e1_idx1, e1_idx2 = tri_edges[e1]
            p1, p2 = points[e1_idx1], points[e1_idx2]
            
            is_boundary_edge = False
            for j in range(boundary_edges.shape[0]):
                be_idx1, be_idx2 = boundary_edges[j]
                
                # If this triangle edge is itself a boundary edge, it's valid
                if (e1_idx1 == be_idx1 and e1_idx2 == be_idx2) or (e1_idx1 == be_idx2 and e1_idx2 == be_idx1):
                    is_boundary_edge = True
                    break
                
                # Otherwise, check if it intersects with a boundary edge
                p3, p4 = points[be_idx1], points[be_idx2]
                
                # Skip if they share an endpoint (they naturally meet at a vertex)
                if e1_idx1 == be_idx1 or e1_idx1 == be_idx2 or e1_idx2 == be_idx1 or e1_idx2 == be_idx2:
                    continue
                
                # Check for intersection
                if do_edges_intersect(p1, p2, p3, p4):
                    valid = False
                    break
            
            if not valid or is_boundary_edge:
                break
        
        # Also filter triangles whose centroids are outside the polygon
        if valid:
            centroid = (points[v0] + points[v1] + points[v2]) / 3.0
            valid = is_point_inside_polygon(centroid, points)
        
        # If valid, keep this triangle
        if valid:
            valid_triangles[count] = triangle
            count += 1
    
    return valid_triangles[:count]

@nb.njit
def is_point_inside_polygon(point, polygon):
    """
    Ray casting algorithm to determine if point is inside polygon.
    
    Parameters:
        point (numpy.ndarray): Point to test [x, y]
        polygon (numpy.ndarray): Polygon vertices [n x 2]
        
    Returns:
        bool: True if point is inside polygon, False otherwise
    """
    x, y = point
    inside = False
    n = len(polygon)
    
    p1x, p1y = polygon[0]
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
        p1x, p1y = p2x, p2y
    
    return inside


class WeightSet:
    """Custom weightset class to handle comparison and addition of weights"""

    def __init__(self, angle=0.0, area=0.0):
        self.angle = float(angle)
        self.area = float(area)

    def __lt__(self, other):
        """Custom comparison: prioritize angle, then area"""
        return self.angle < other.angle or (self.angle == other.angle and self.area < other.area)

    def __add__(self, other):
        """Addition keeps the maximum angle and sums areas"""
        return WeightSet(max(self.angle, other.angle), self.area + other.area)

    def __repr__(self):
        return f"WeightSet(angle={self.angle}, area={self.area})"


def calculate_triangle_area(v1: np.ndarray, v2: np.ndarray, v3: np.ndarray) -> float:
    """Calculate the area of a triangle given three vertices"""
    return 0.5 * np.linalg.norm(np.cross(v2 - v1, v3 - v1))


def calculate_dihedral_angle(
    v1: np.ndarray,
    v2: np.ndarray,
    v3: np.ndarray,
    adjacent_triangles: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> float:
    """
    Calculate the maximum dihedral angle between the proposed triangle
    and existing adjacent triangles
    """
    # Ensure float type for calculations
    v1 = np.asarray(v1, dtype=float)
    v2 = np.asarray(v2, dtype=float)
    v3 = np.asarray(v3, dtype=float)

    # Calculate triangle normal
    normal = np.cross(v2 - v1, v3 - v1)
    normal = normal / np.linalg.norm(normal)

    max_angle = 0.0
    for adj_triangle in adjacent_triangles:
        # Ensure float type for adjacent triangles
        adj_triangle = [np.asarray(v, dtype=float) for v in adj_triangle]

        # Calculate adjacent triangle normal
        adj_normal = np.cross(adj_triangle[1] - adj_triangle[0], adj_triangle[2] - adj_triangle[0])
        adj_normal = adj_normal / np.linalg.norm(adj_normal)

        # Calculate angle between normals
        angle = np.arccos(np.clip(np.dot(normal, adj_normal), -1.0, 1.0))
        max_angle = max(max_angle, angle)

    return max_angle


def triangulate_hole(boundary_vertices: List[np.ndarray]) -> List[Tuple[int, int, int]]:
    """
    Triangulate a 3D polygon (hole boundary) with min-max dihedral angle criterion

    Args:
        boundary_vertices: List of 3D vertices defining the hole boundary

    Returns:
        List of triangles as vertex index triples
    """
    # Ensure vertices are float type
    boundary_vertices = [np.asarray(v, dtype=float) for v in boundary_vertices]

    n = len(boundary_vertices)
    if n < 3:
        return []

    # Initialize dynamic programming tables
    W = [[None for _ in range(n)] for _ in range(n)]
    lambda_table = [[None for _ in range(n)] for _ in range(n)]

    # Initialize base cases (triangles)
    for i in range(n - 1):
        W[i][i + 1] = WeightSet(angle=0, area=0)

    # Initialize base cases (triangles)
    for i in range(n - 2):
        W[i][i + 2] = WeightSet(
            angle=calculate_dihedral_angle(
                boundary_vertices[i],
                boundary_vertices[i + 1],
                boundary_vertices[i + 2],
                [],  # No adjacent triangles for initial triangulation
            ),
            area=calculate_triangle_area(
                boundary_vertices[i], boundary_vertices[i + 1], boundary_vertices[i + 2]
            ),
        )

    # Dynamic programming to find minimum weight triangulation
    for j in range(3, n):
        for i in range(n - j):
            k = i + j
            min_weight = None
            min_m = None

            for m in range(i + 1, k):
                # Combine weights of sub-triangulations
                current_weight = WeightSet(
                    angle=max(
                        W[i][m].angle,
                        W[m][k].angle,
                        calculate_dihedral_angle(
                            boundary_vertices[i],
                            boundary_vertices[m],
                            boundary_vertices[k],
                            [],  # Simplified for demonstration
                        ),
                    ),
                    area=W[i][m].area
                    + W[m][k].area
                    + calculate_triangle_area(
                        boundary_vertices[i], boundary_vertices[m], boundary_vertices[k]
                    ),
                )

                if min_weight is None or current_weight < min_weight:
                    min_weight = current_weight
                    min_m = m

            W[i][k] = min_weight
            lambda_table[i][k] = min_m

    # Reconstruct triangulation
    def recover_triangulation(i, k):
        if k - i < 2:
            return []

        m = lambda_table[i][k]
        if m is None:
            return []

        return recover_triangulation(i, m) + recover_triangulation(m, k) + [(i, m, k)]

    hole_triangulation = np.array(recover_triangulation(0, n - 1))

    x = np.setdiff1d(np.arange(len(boundary_vertices)), np.array(hole_triangulation))
    missing_cells = [[i - 1, i, i + 1] for i in x]
    
    return np.vstack((hole_triangulation, missing_cells))
