"""
Filename: file.py
Author: Matúš Moravčík xmorav48
Brief: Handles IO file operations
"""

import os
import yaml
from hole_filling_pckg.model import Model
from hole_filling_pckg.utils import compute_cells_normal

license_text = (
    "# Copyright 2020 Google LLC.\n"
    "#\n"
    "# This work is licensed under the Creative Commons Attribution 4.0\n"
    "# International License. To view a copy of this license, visit\n"
    "# http://creativecommons.org/licenses/by/4.0/ or send a letter\n"
    "# to Creative Commons, PO Box 1866, Mountain View, CA 94042, USA.\n"
)


def load_yaml(path: str):
    with open(path, "r") as file:
        return yaml.safe_load(file)


def get_files_with_suffix(dir, suffixes=(".stl", ".obj")) -> list[str]:
    return [f for f in os.listdir(dir) if f.endswith(suffixes)]


def get_file_name(path: str) -> str:
    return path.rsplit("/", maxsplit=1)[-1]


def get_file_name_without_extension(path: str) -> str:
    filename, _ = split_extension(get_file_name(path))
    return filename


def get_file_extension(path: str) -> str:
    return path.rsplit(".", maxsplit=1)[-1]


def split_extension(filename: str) -> str:
    return filename.rsplit(".", maxsplit=1)


def create_directory_if_not_exists(directory_path):
    """Create a directory if it does not exist."""
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        print(f"Directory '{directory_path}' created.")


def export_model(model: Model, model_format: str, file_path: str, out_dir: str):
    create_directory_if_not_exists(out_dir)

    filename, extension = split_extension(get_file_name(file_path))

    if model_format == "same":
        if extension == "obj":
            return save_obj(model, filename, out_dir)
        elif extension == "stl":
            return save_stl(model, filename, out_dir)
        else:
            raise ValueError("Unsupported model format for export: " + extension)

    elif model_format == "obj":
        return save_obj(model, filename, out_dir)
    elif model_format == "stl":
        return save_stl(model, filename, out_dir)
    else:
        raise ValueError("Invalid model format: " + model_format)


def save_obj(model: Model, filename, out_dir):
    file = f"{out_dir}/{filename}.obj"
    with open(file, "w") as f:
        # Write license
        f.write(license_text + "\n")

        # Vertices
        for p in model.points:
            f.write(f"v {p[0]} {p[1]} {p[2]}\n")

            # Vertex normals
        for n in model.normals:
            f.write(f"vn {n[0]} {n[1]} {n[2]}\n")

            # Faces (v//vn per vertex)
        for face in model.cells:
            f.write(
                f"f {face[0]+1}//{face[0]+1} {face[1]+1}//{face[1]+1} {face[2]+1}//{face[2]+1}\n"
            )

    return file


def save_stl(model: Model, filename, out_dir):
    file = f"{out_dir}/{filename}.stl"
    with open(file, "w") as f:
        normals = compute_cells_normal(model.points[model.cells])

        solid_name = "model"

        f.write(f"solid {solid_name}\n")

        for cell_idx in range(model.cells.shape[0]):
            face = model.cells[cell_idx]
            p0 = model.points[face[0]]
            p1 = model.points[face[1]]
            p2 = model.points[face[2]]
            normal = normals[cell_idx]

            f.write(f"  facet normal {normal[0]} {normal[1]} {normal[2]}\n")
            f.write("    outer loop\n")
            f.write(f"      vertex {p0[0]} {p0[1]} {p0[2]}\n")
            f.write(f"      vertex {p1[0]} {p1[1]} {p1[2]}\n")
            f.write(f"      vertex {p2[0]} {p2[1]} {p2[2]}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")

        f.write(f"endsolid {solid_name}\n")

    return file
