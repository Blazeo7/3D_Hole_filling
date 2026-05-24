"""
Filename: utils.py
Author: Matúš Moravčík xmorav48
Brief: Utility functions.
"""

import numpy as np
import numba as nb
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image


@nb.njit(nb.float64[:](nb.float64[:, :]))
def circumcenter_3D(cell_points):
    # Extract points
    A, B, C = cell_points[0], cell_points[1], cell_points[2]

    # Calculate edge vectors
    AB = B - A
    AC = C - A

    # Calculate normal vector of the triangle's plane
    normal = np.cross(AB, AC)

    # Check for degenerate triangle (collinear points)
    normal_mag = np.linalg.norm(normal)
    if normal_mag < 1e-10:
        # Return midpoint if triangle is degenerate
        return (A + B + C) / 3

    # Normalize the normal vector
    normal = normal / normal_mag

    # Compute sides of the triangle
    a = np.linalg.norm(B - C)
    b = np.linalg.norm(C - A)
    c = np.linalg.norm(A - B)

    # Compute coefficients
    alpha = a * a * (b * b + c * c - a * a)
    beta = b * b * (c * c + a * a - b * b)
    gamma = c * c * (a * a + b * b - c * c)

    # Total coefficient
    total = alpha + beta + gamma

    # Compute circumcenter
    circumcenter = (alpha * A + beta * B + gamma * C) / total

    return circumcenter


@nb.njit(nb.bool_[:](nb.bool_[:, :]))
def np_all_axis1(x):
    """Numba compatible version of np.all(x, axis=1)."""
    out = np.ones(x.shape[0], dtype=np.bool_)
    for i in range(x.shape[1]):
        out = np.logical_and(out, x[:, i])
    return out


@nb.njit(nb.bool_[:](nb.bool_[:, :]))
def np_any_axis1(x):
    """Numba compatible version of np.any(x, axis=1)."""
    out = np.zeros(x.shape[0], dtype=np.bool_)
    for i in range(x.shape[1]):
        out = np.logical_or(out, x[:, i])
    return out


@nb.njit()
def np_delete(arr, indices):
    mask = np.ones(arr.shape[0], dtype=np.bool_)
    mask[indices] = False
    return arr[mask]


@nb.njit(
    [
        nb.float64[:](nb.float64[:]),
        nb.float64[:, :](nb.float64[:, :]),
    ]
)
def symmetric_log_scaling(x):
    scaled_value = np.sign(x) * np.clip(np.log2(np.abs(x)), a_min=0.0, a_max=1000)
    return scaled_value


@nb.njit()
def n_root_scaling(x, n):
    return np.sign(x) * np.pow(np.abs(x), 1 / n)


@nb.njit(nb.float64(nb.float64[:]))
def get_greatest_absolute_value(x: np.ndarray):
    return max(-np.min(x), np.max(x))


@nb.njit(
    [
        nb.float64[:](nb.float64[:], nb.optional(nb.float64)),
        nb.float64[:, :](nb.float64[:, :], nb.optional(nb.float64)),
    ]
)
def normalize_symetrical(arr, bounds=None):
    if bounds is None:
        bounds = max(-arr.min(), arr.max())
    return (arr + bounds) / (bounds * 2)


# @nb.njit
# def compute_norms(vectors):
#     num_vectors = vectors.shape[0]
#     norms = np.empty(num_vectors, dtype=np.float64)

#     for i in range(num_vectors):
#         norm = 0.0
#         for j in range(vectors.shape[1]):
#             norm += vectors[i, j] ** 2
#         norms[i] = np.sqrt(norm)

#     return norms


@nb.njit(nb.float64[:, :](nb.float64[:]))
def get_tangent_plane_basis(normal):
    # Estimate tangent vectors T1 and T2 orthogonal to normal
    T1 = np.cross(normal, np.array([1.0, 0.0, 0.0]))
    if np.linalg.norm(T1) < 1e-6:  # Check if T1 is close to zero
        T1 = np.cross(normal, np.array([0.0, 1.0, 0.0]))
    T1 /= np.linalg.norm(T1)  # Normalize T1
    T2 = np.cross(normal, T1)  # Ensure T2 is orthogonal to both normal and T1
    T2 /= np.linalg.norm(T2)

    T1_T2 = np.empty((2, 3), dtype=np.float64)
    T1_T2[0] = T1
    T1_T2[1] = T2

    return T1_T2


@nb.njit(
    [
        nb.int64[:](nb.int64[:, :]),
        nb.int64[:](nb.uint32[:, :]),
    ]
)
def cells_to_faces(cells: np.ndarray):
    return np.hstack((np.full(shape=(cells.shape[0], 1), fill_value=3), cells)).ravel()


@nb.njit(nb.float64[:](nb.float64[:, :]))
def compute_norms(vectors):
    return np.sqrt((vectors**2).sum(axis=1))


@nb.njit(nb.float64(nb.float64[:], nb.float64[:], nb.float64[:]))
def calculate_area(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.float64:
    return abs((p1[0] * (p2[1] - p3[1]) + p2[0] * (p3[1] - p1[1]) + p3[0] * (p1[1] - p2[1])) / 2.0)


@nb.njit(nb.float64[:, :](nb.float64[:, :]))
def normalize_vectors(vectors):
    norms = compute_norms(vectors)
    vectors /= norms[:, np.newaxis]
    return vectors


def values_to_rgb(values, cmap_name="bwr"):
    cmap = plt.get_cmap(cmap_name)
    flat_values = values.flatten()
    colors = cmap(flat_values)[:, :3]
    return colors.reshape(*values.shape, 3)


@nb.njit(nb.float64[:, :](nb.float64[:, :, :]))
def compute_cells_normal(points):
    p0 = points[:, 0, :]
    p1 = points[:, 1, :]
    p2 = points[:, 2, :]

    # Calculate normal (simple cross product)
    u = p1 - p0
    v = p2 - p0

    return normalize_vectors(np.cross(u, v))


@nb.njit()
def normalize(arr: np.ndarray):
    min_val = np.min(arr)
    max_val = np.max(arr)
    return (arr - min_val) / (max_val - min_val)


def bgr_cmap() -> matplotlib.colors.LinearSegmentedColormap:
    gist_rainbow = plt.get_cmap("gist_rainbow")
    colors = gist_rainbow(np.linspace(0, 0.8, 1024))
    return matplotlib.colors.LinearSegmentedColormap.from_list("", colors)


def rgb_cmap() -> matplotlib.colors.LinearSegmentedColormap:
    gist_rainbow = plt.get_cmap("gist_rainbow")
    # Get the colors from the colormap
    colors = gist_rainbow(np.linspace(0, 0.8, 1024))
    # Reverse the order of the color channels from BGR to RGB
    colors = colors[:, [2, 1, 0]]  # Rearranging the channels
    return matplotlib.colors.LinearSegmentedColormap.from_list("", colors)


def create_curvature_image(data: np.ndarray, bounds: np.float64 = None) -> np.ndarray:
    """Preprocess 512x512 data to apply colormap and convert to image format."""
    # Normalize data to range [0, 1] if it's not already
    data = normalize_symetrical(symmetric_log_scaling(data, base=2), bounds=bounds)
    # data = normalize_symetrical(n_root_scaling(data, 5), bounds=bounds)

    # Apply the colormap
    cmap = bgr_cmap()
    colored_data = cmap(data)[:, :, :3]  # Drop alpha channel if present

    # Convert RGB to BGR by flipping the last axis
    bgr_data = colored_data[:, :, ::-1]

    bgr_data = np.flipud(bgr_data)

    # Convert to uint8 for image saving
    bgr_data = (bgr_data * 255).astype(np.uint8)

    return bgr_data


def custom_cmap(values: np.ndarray, bounds=None) -> np.ndarray:
    colors = np.array(
        [
            [0.0, 0.0, 255.0],  # Blue
            [0.0, 255.0, 255.0],  # Cyan
            [0.0, 255.0, 0.0],  # Green
            [255.0, 255.0, 0.0],  # Yellow
            [255.0, 0.0, 0.0],  # Red
        ]
    )

    # Clamp value to [0, 1]
    normalized_values = normalize_symetrical(symmetric_log_scaling(values), bounds=bounds)
    normalized_values = np.clip(normalized_values, 0.0, 1.0)

    # Scale value to 0-4 range (number of segments = 4)
    scaled = normalized_values * (len(colors) - 1)

    idx = np.floor(scaled).astype(int)
    idx = np.clip(idx, 0, len(colors) - 2)
    frac = scaled - idx

    # Interpolate between color stops
    interpolated = (1 - frac)[..., None] * colors[idx] + frac[..., None] * colors[idx + 1]
    return np.round(interpolated).astype(np.uint8)


def get_value_from_color(color: np.ndarray, value_range: float) -> np.ndarray:
    normalized_color = color / 255.0

    max_color = color.argmax()
    normalized_value = 0

    if max_color == 1:  # green
        if normalized_color[0] > normalized_color[2]:  # red
            normalized_value = 0.5 + normalized_color[0] / 4

        else:  # blue
            normalized_value = 0.5 - normalized_color[2] / 4

    else:  # red/blue
        g = normalized_color[1]

        if max_color == 0:  # red
            normalized_value = 1.0 - g / 4
        else:  # blue
            normalized_value = 0.0 + g / 4

    return denormalize_symetrical(normalized_value, value_range)


@nb.njit()
def binary_search(arr: np.ndarray, element):
    n = arr.shape[0]
    left = 0
    right = n - 1

    while left <= right:
        mid = (left + right) // 2
        mid_element = arr[mid]

        if element > mid_element:
            left = mid + 1
        else:
            right = mid - 1

    return left if arr[left] == element else -1


@nb.njit()
def get_edge_direction_in_cell(cell: np.ndarray, edge: np.ndarray):
    pos_first_vertex = np.flatnonzero(cell == edge[0])[0]
    pos_second_vertex = np.flatnonzero(cell == edge[1])[0]

    dist = pos_first_vertex - pos_second_vertex

    return dist if dist >= 0 else len(cell) + dist


@nb.njit()
def find_cell_containing_edge(cells: np.ndarray, edge: np.ndarray):
    matching_cells = cells[np.sum(np.isin(cells, edge), axis=1) == 2]

    return matching_cells[0]


@nb.njit()
def get_boundary_cells(cells: np.ndarray, boundary_points: np.ndarray):
    boundary_cells = cells[np_any_axis1(np.isin(cells, boundary_points))]
    return boundary_cells[~np_all_axis1(np.isin(boundary_cells, boundary_points))]


@nb.njit()
def denormalize_symetrical(x, bounds):
    return -bounds + x * bounds * 2


@nb.njit()
def get_pixel_color(image: np.ndarray, u: np.float64, v: np.float64):
    dim = image.shape
    x = int(u * (dim[0] - 1))
    y = int(v * (dim[1] - 1))
    return image[y, x]


def get_original_value_from_bgr(bgr_color: np.ndarray, bounds: np.float64) -> float:
    """Find the original value that generated a given BGR color."""
    cmap = bgr_cmap()

    # Generate the lookup table
    values = np.linspace(0, 1, 256)
    cmap_colors = cmap(values)[:, :3]  # RGB colors
    cmap_bgr = cmap_colors[:, ::-1]  # Convert to BGR

    # Compute the distance to find the closest match
    distances = np.linalg.norm(cmap_bgr - bgr_color / 255.0, axis=1)
    closest_index = np.argmin(distances)

    return denormalize_symetrical(values[closest_index], bounds)  # Return the corresponding value


def augment_image(img: Image.Image, augs: dict) -> list[Image.Image]:
    augmented_images = []

    for angle in augs["rotations"]:
        augmented_images.append(img.rotate(angle))

    if "vertical" in augs["flips"]:
        augmented_images.append(img.transpose(Image.FLIP_TOP_BOTTOM))

    if "horizontal" in augs["flips"]:
        augmented_images.append(img.transpose(Image.FLIP_LEFT_RIGHT))

    return augmented_images


@nb.njit
def calculate_hole_area(cells: np.ndarray, points: np.ndarray):
    area = 0.0

    for cell in cells:
        p1, p2, p3 = points[cell]
        area += calculate_area(p1, p2, p3)

    return area


@nb.njit()
def np_mean_axis_0(values: np.ndarray):
    return np.sum(values, axis=0) / values.shape[0]
