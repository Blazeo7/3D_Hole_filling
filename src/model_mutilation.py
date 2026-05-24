"""
Filename: model_mutilation.py
Author: Matúš Moravčík xmorav48
Brief: Mutilates models.
"""

from hole_filling_pckg.model import Model
from hole_filling_pckg.model_loader import ModelLoader
from hole_filling_pckg.segmentation import Segmentation
from file import load_yaml, export_model

CONFIG_PATH = "../configs/model_mutilation.yaml"


def load_model(file) -> Model:
    model_loader = ModelLoader(model_config["model_path"])
    model_loader = ModelLoader(file)
    model = model_loader.get_clean_model(verbose=False)
    model.resize()
    model.compute_neighborhood()
    return model


if __name__ == "__main__":
    config = load_yaml(CONFIG_PATH)
    model_config = config["model_config"]
    hole_config = config["hole"]

    model = load_model(model_config["model_path"])

    segmentation = Segmentation(model, hole_config["hole_count"])
    segmentation.run_geodesic(
        hole_config["hole_size"],
        hole_config["generation_strategy"],
        None,
        hole_config["random_seed"],
    )

    removed_points = segmentation.get_all_segment_points()
    holed_model = model.remove(removed_points)

    created_file = export_model(
        holed_model,
        model_config["out_format"],
        model_config["model_path"],
        model_config["out_dir"],
    )

    print("Created: " + created_file)
