"""
Filename: model_repair.py
Author: Matúš Moravčík xmorav48
Brief:  Fills and repairs holes in 3D models using inpainting and reconstruction techniques..
"""

from hole_filling_pckg.model import *
from hole_filling_pckg.parametrization import *
from hole_filling_pckg.curvature import *
from hole_filling_pckg.interpolation import *
from hole_filling_pckg.utils import *
from hole_filling_pckg.model_loader import *
from hole_filling_pckg.segment import *
from hole_filling_pckg.segmentation import *
from hole_filling_pckg.vizualizer import *
from hole_filling_pckg.hole_generator import *
from hole_filling_pckg.hole import *
from hole_filling_pckg.triangulation import *
from hole_filling_pckg.reconstruction import *
from hole_filling_pckg.mesh_preprocessing import *
from hole_filling_pckg.smoothing import *
from file import *
import numpy as np
import numba as nb
import os
from PIL import Image
from simple_lama_inpainting import SimpleLama

CONFIG_PATH = "../configs/model_repair.yaml"

config = load_yaml(CONFIG_PATH)

MODEL_CONFIG = config["model_config"]
SEGMENT_CONFIG = config["segment"]
RECONSTRUCTION_CONFIG = config["reconstruction"]
INPAINTING_CONFIG = config["inpainting"]
INPAINT_OUT_PATH = INPAINTING_CONFIG["save_image_dir"]
IMAGE_SUFFIX = INPAINTING_CONFIG["image_format"]
FILENAME = get_file_name_without_extension(MODEL_CONFIG["path"])
LAMA_MODEL_PATH = INPAINTING_CONFIG["model_path"]


def load_model():
    model_loader = ModelLoader(MODEL_CONFIG["path"])
    model = model_loader.get_clean_model(verbose=config["verbose"])
    model.resize()
    model.compute_neighborhood()
    return model


def create_hole_models(holes: List[Hole]) -> List[Model]:
    hole_models = list()

    for hole in holes:
        model = Model(
            hole.get_points(),
            hole.get_cells(),
            np.zeros(shape=hole.get_points().shape, dtype=np.float64),
        )
        model.compute_neighborhood()

        hole_models.append(model)

    return hole_models


def correct_normals(
    model: Model, hole_models: List[Model], ordered_hole_boundaries: List[np.ndarray]
):
    for idx, hole_model in enumerate(hole_models):
        edge = np.array([0, 1])
        hole_cell = find_cell_containing_edge(hole_model.cells, edge)
        model_cell = find_cell_containing_edge(model.cells, edge=ordered_hole_boundaries[idx][edge])

        hole_edge_dir = get_edge_direction_in_cell(hole_cell, edge)
        model_edge_dir = get_edge_direction_in_cell(model_cell, ordered_hole_boundaries[idx][edge])

        hole_model.compute_normals()

        if hole_edge_dir == model_edge_dir:
            hole_model.flip_normals()


def fill_holes(model: Model):
    # Hole detection
    boundary_edges = get_boundary_edges(model.cells)
    ordered_hole_boundaries = get_ordered_holes_boundaries(boundary_edges)

    if config["verbose"]:
        print(f"Detected holes: {len(ordered_hole_boundaries)}")

    # Holes triangulation
    holes = traingulate(model, ordered_hole_boundaries)

    # Holes subdivision
    for hole in holes:
        hole.refine(SEGMENT_CONFIG["filled_hole_density_factor"])

    hole_models = create_hole_models(holes)

    # Holes normal correction
    correct_normals(model, hole_models, ordered_hole_boundaries)

    hole_point_ids = list()
    hole_boundary_point_ids = list()

    for idx, hole_model in enumerate(hole_models):
        shared_points = np.full(shape=hole_model.n_points, fill_value=-1, dtype=np.int32)
        shared_points[: ordered_hole_boundaries[idx].shape[0]] = ordered_hole_boundaries[idx]

        shared = shared_points.copy()
        model.merge(hole_model, shared_points)
        hole_point_ids.append(shared_points)
        hole_boundary_point_ids.append(shared)

    model.compute_neighborhood()

    return hole_point_ids


def get_segment(model: Model, hole_point_ids):
    hole_cells = extract_cells(model.cells, hole_point_ids)
    hole_area = calculate_hole_area(hole_cells, model.points)

    segment_size = hole_area / SEGMENT_CONFIG["hole_area_ratio"]

    segemt_points = extract_segment(model, hole_point_ids, segment_size)

    segment_point_indices = np.flatnonzero(segemt_points)
    segment_cells = extract_cells(model.cells, segment_point_indices)
    segment_point_indices = np.unique(segment_cells)

    return segment_cells, segment_point_indices


def parametrize_segment(model: Model, segment_cells: np.ndarray, segment_point_indices: np.ndarray):
    edges = get_boundary_edges(segment_cells)
    ordered_boundaries, _ = order_edges(edges)
    parametrize(model, segment_point_indices, ordered_boundaries, bounds="square")


def get_curvature_map(model: Model, segment_cells: np.ndarray):
    grid_size = INPAINTING_CONFIG["image_size"]
    grid = np.zeros(shape=(grid_size, grid_size), dtype=np.float64)
    interpolated_curvature = barycentric_interpolation(
        segment_cells, model.uv_coordinates, model.curvature, grid
    )

    curvature_map = custom_cmap(interpolated_curvature, bounds=None)
    return curvature_map


def generate_hole_mask(model: Model, segment_cells: np.ndarray, hole_point_ids: np.ndarray):
    grid_size = INPAINTING_CONFIG["image_size"]
    grid = np.empty(shape=(grid_size, grid_size), dtype=np.uint8)
    mask = np.zeros(shape=model.n_points, dtype=np.float64)
    mask[hole_point_ids] = 255

    hole_mask = barycentric_interpolation(segment_cells, model.uv_coordinates, mask, grid)

    binary_mask = hole_mask < 254.0
    binary_mask = ((~binary_mask) * 255).astype(np.uint8)
    binary_mask = binary_mask
    return binary_mask


def save_images(curvature_map, hole_mask, id: int):
    filename = f"{FILENAME}_{id}"

    create_directory_if_not_exists(INPAINT_OUT_PATH)

    image = Image.fromarray(curvature_map)
    image.save(f"{INPAINT_OUT_PATH}/{filename}.{IMAGE_SUFFIX}", IMAGE_SUFFIX)

    image = Image.fromarray(hole_mask)
    image.save(f"{INPAINT_OUT_PATH}/{filename}_mask.{IMAGE_SUFFIX}", IMAGE_SUFFIX)


def inpaint(curvature_image, mask, id: int):
    filename = f"{FILENAME}_{id}"

    if LAMA_MODEL_PATH is not None:
        os.environ["LAMA_MODEL"] = LAMA_MODEL_PATH
    else:
        del os.environ["LAMA_MODEL"]

    lama = SimpleLama()

    inpainted_image = lama(curvature_image, mask)

    inpainted_image_filename = f"{INPAINT_OUT_PATH}/{filename}_inpainted.{IMAGE_SUFFIX}"
    inpainted_image.save(inpainted_image_filename)

    return inpainted_image


def reconstruct_segment(
    model: Model, inpainted_image: np.ndarray, hole_point_ids: np.ndarray, curvature_range: float
):
    hole_cells = extract_cells(model.cells, hole_point_ids)
    boundary_edges = get_boundary_edges(hole_cells)
    hole_boundary_point_ids, _ = order_edges(boundary_edges)

    hole_boundary_points = hole_boundary_point_ids[hole_boundary_point_ids != -1]

    best_points = reconstruct(
        model,
        np.array(inpainted_image),
        hole_boundary_points,
        np.sort(hole_point_ids),
        curvature_range,
        RECONSTRUCTION_CONFIG,
    )

    model.points = best_points
    model.compute_normals()


def smooth(model: Model, hole_point_ids: np.ndarray):
    hole_cells = extract_cells(model.cells, hole_point_ids)
    boundary_edges = get_boundary_edges(hole_cells)
    hole_boundary_point_ids, _ = order_edges(boundary_edges)

    inner_hole_points = hole_point_ids[~np.isin(hole_point_ids, hole_boundary_point_ids)]

    laplacian_smoothing(model, inner_hole_points, RECONSTRUCTION_CONFIG["smoothing_iterations"])


def main():
    model = load_model()
    model.curvature = compute_curvature(model, np.arange(model.n_points))
    holes_points = fill_holes(model)

    for hole_id, hole_point_ids in enumerate(holes_points):
        hole_point_ids = holes_points[hole_id]
        segment_cells, segment_point_indices = get_segment(model, hole_point_ids)
        parametrize_segment(model, segment_cells, segment_point_indices)

        curvature_map = get_curvature_map(model, segment_cells)
        hole_mask = generate_hole_mask(model, segment_cells, hole_point_ids)

        save_images(curvature_map, hole_mask, hole_id)

        inpainted_image = inpaint(curvature_map, hole_mask, hole_id)

        curvature_range = get_greatest_absolute_value(
            symmetric_log_scaling(model.curvature[segment_point_indices])
        )

        reconstruct_segment(model, inpainted_image, hole_point_ids, curvature_range)

        smooth(model, hole_point_ids)

        export_model(model, MODEL_CONFIG["format"], MODEL_CONFIG["path"], MODEL_CONFIG["out_dir"])


if __name__ == "__main__":
    main()
