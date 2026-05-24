"""
Filename: vizualizer.py
Author: Matúš Moravčík xmorav48
Brief: Mesh vizualization
"""

from .utils import cells_to_faces, get_greatest_absolute_value
import pyvista as pv
import numpy as np


class Vizualizer:
    def __init__(self):
        self.plotter: pv.Plotter | None = None

    def create_plotter(self):
        if self.plotter is not None:
            self.plotter.close()

        self.plotter = pv.Plotter(notebook=True)

    def add_mesh(
        self,
        points,
        cells,
        scalars=None,
        color=None,
        cmap=None,
        symmetric=False,
        clim=None,
        show_edges=False,
        backfaces=False,
        normals=None,
        show_scalar_bar=True,
    ):
        mesh = pv.PolyData(points, faces=cells_to_faces(cells))

        if scalars is None and symmetric:
            raise ValueError("if `symmetric` is True, the scalars array has to be provided!")
        if symmetric:
            max_limit = get_greatest_absolute_value(scalars)
            clim = (-max_limit, max_limit)

        if backfaces:
            backface_params = {"color": [0.2, 0.2, 0.2]}
        else:
            backface_params = {}

        self.plotter.add_mesh(
            mesh,
            scalars=scalars,
            color=color,
            cmap=cmap,
            clim=clim,
            show_edges=show_edges,
            backface_params=backface_params,
            show_scalar_bar=show_scalar_bar,
        )

        if normals is not None:
            self.plotter.add_arrows(points, normals, mag=0.01, color="r", show_scalar_bar=False)

    def add_points(self, points: np.ndarray, scalars=None, color="r", size=1, cmap=None):
        self.plotter.add_points(
            points,
            render_points_as_spheres=True,
            scalars=scalars,
            cmap=cmap,
            color=color,
            point_size=size,
        )

    def add_lines(self, points: np.ndarray, color="r", width=1, connected=True):
        self.plotter.add_lines(points, color=color, connected=connected, width=width)

    def show(self):
        self.plotter.show()
