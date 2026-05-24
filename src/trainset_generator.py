"""
Filename: trainset_generator.py
Author: Matúš Moravčík xmorav48
Brief: Generates training dataset with augmentation.
"""
from hole_filling_pckg.parametrization import *
from hole_filling_pckg.curvature import *
from hole_filling_pckg.interpolation import *
from hole_filling_pckg.utils import *
from hole_filling_pckg.model_loader import *
from hole_filling_pckg.model import *
from hole_filling_pckg.segment import *
from hole_filling_pckg.segmentation import *
from hole_filling_pckg.vizualizer import *
from hole_filling_pckg.hole_generator import *
from hole_filling_pckg.hole import *
from hole_filling_pckg.triangulation import *
from hole_filling_pckg.reconstruction import *
from hole_filling_pckg.mesh_preprocessing import *
from hole_filling_pckg.hole_generator import *

import numpy as np
from PIL import Image
from file import get_files_with_suffix, load_yaml, create_directory_if_not_exists

CONFIG_PATH = "../configs/trainest_generator.yaml"
CONFIG = load_yaml(CONFIG_PATH)

PATHS = CONFIG["paths"]
OUT_PATH_IMAGES = PATHS["out_path_images"]
OUT_PATH_MASKS = PATHS["out_path_masks"]
IN_PATH = PATHS["in_path"]

IMAGE_SETTINGS = CONFIG["image_settings"]
AUGS = IMAGE_SETTINGS["augmentations"]
AUGS_MASKS = AUGS["masks"]
AUGS_IMAGES = AUGS["curvature_map"]
IMAGES_SUFFIX = IMAGE_SETTINGS["images_suffix"]
SEGMENT_COUNTS = IMAGE_SETTINGS["segment_count"]
IMAGE_SIZE = IMAGE_SETTINGS["image_size"]

VERBOSE = CONFIG["verbose"]


def generate_image(segment: Segment, name: str):
    model = segment.model

    # Parametrization
    try:
        edges = get_boundary_edges(segment.get_cells(segment.cells))
        ordered_boundaries, _ = order_edges(edges)

        parametrize(model, segment.point_ids, ordered_boundaries, bounds="square")
    except:
        if VERBOSE:
            print(f"Parametrization failed due to discontinuous boundaries detected on segment {segment.id}.")
        return

    # Curvature
    curvatures = compute_curvature(model, segment.point_ids)
    segment.set_curvature(curvatures, segment.point_ids)

    # Interpolation
    grid = np.zeros(shape=(IMAGE_SIZE, IMAGE_SIZE), dtype=np.float64)
    cells = segment.get_all_cells()

    interpolated_curvature = barycentric_interpolation(
        cells, model.uv_coordinates, model.curvature, grid
    )
    curvature_map = custom_cmap(interpolated_curvature)

    # Hole mask generation
    mask = np.ones(model.n_points)
    generate_hole_in_param(model, segment.point_ids, mask, IMAGE_SETTINGS["random_seed"])
    binary_mask = generate_hole_mask(
        segment.get_uv_coordinates(), mask[segment.point_ids], IMAGE_SIZE
    )
    binary_mask = ~(binary_mask * 255)

    # Image processing
    image = Image.fromarray(curvature_map)
    mask_image = Image.fromarray(binary_mask)

    for i, curvature_image_augs in enumerate(augment_image(image, AUGS_IMAGES)):
        for j, mask_image_augs in enumerate(augment_image(mask_image, AUGS_MASKS)):
            curvature_image_augs.save(
                f"{OUT_PATH_IMAGES}/{name}I{i}M{j}.{IMAGES_SUFFIX}", IMAGES_SUFFIX
            )
            mask_image_augs.save(
                f"{OUT_PATH_MASKS}/{name}I{i}M{j}_mask.{IMAGES_SUFFIX}", IMAGES_SUFFIX
            )


def main():
    files = get_files_with_suffix(IN_PATH)
    create_directory_if_not_exists(OUT_PATH_IMAGES)
    create_directory_if_not_exists(OUT_PATH_MASKS)
    

    for file in files:
        filename = file.rsplit(".", maxsplit=1)[0]
        if VERBOSE:
            print(f"Generating from {file} ...")

        model_loader = ModelLoader(f"{IN_PATH}/{file}")
        model = model_loader.get_clean_model(verbose=False)
        model.resize()
        model.compute_neighborhood()

        # Segmentation
        for segment_count in SEGMENT_COUNTS:
            segmentation = Segmentation(model, segment_count)
            segmentation.run_geodesic(1.0, "fss", None, IMAGE_SETTINGS["random_seed"])

            for i in range(segment_count):
                segment = segmentation.get_segment(i)
                generate_image(segment, f"{filename}_{segment_count}[{i+1}]")

    if VERBOSE:
        print()


if __name__ == "__main__":
    main()
