"""
Filename: vizualizer.py
Author: Matúš Moravčík xmorav48
Brief: Loads 3D models from STL files and provides optional mesh cleaning.
"""

import numpy as np
import pyvista as pv
from .model import Model


class ModelLoader:
    """Responsible for loading model from .stl files. Provides preprocessing functionality as well."""

    def __init__(self, filepath: str):
        self.mesh = pv.read(filepath)

    def create_model_from_pyvista_mesh(self, mesh):
        return Model(
            mesh.points.astype(np.float64),
            mesh.faces.reshape(-1, 4)[:, 1:].astype(np.uint32),
            mesh.point_normals.astype(np.float64),
        )

    def get_model(self, verbose=False):
        """Loads model from the filepath without any aditional preprocessing"""
        model = self.create_model_from_pyvista_mesh(self.mesh)

        if verbose:
            print(f"Model points: {len(model.points)}")
            print(f"Model cells: {len(model.cells)}")
            print(f"Has normals: {model.normals is not None}")

        return model

    def get_clean_model(self, tolerance: np.float64 = 1e-6, verbose=False):
        """Load model and merge vertices whose distance is lower than tolerance"""
        cleaned_model = self.mesh.clean(tolerance=tolerance)
        self.mesh = cleaned_model

        model = self.get_model(verbose)

        if verbose:
            print(f"Cleaned mesh points: {len(model.points)}")

        return model
