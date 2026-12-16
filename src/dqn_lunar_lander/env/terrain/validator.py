import math
from itertools import pairwise

import numpy as np

from .geometry import TerrainGeometry, TerrainValidationError


class TerrainValidator:
    @staticmethod
    def validate_geometry(geometry: TerrainGeometry) -> None:
        vertices = geometry.vertices
        if len(vertices) < 3:
            raise TerrainValidationError("terrain needs outer slopes and a flat segment")
        if any(
            not math.isfinite(value)
            for point in vertices
            for value in point
        ):
            raise TerrainValidationError("terrain contains a non-finite vertex")
        if any(left[0] >= right[0] for left, right in pairwise(vertices)):
            raise TerrainValidationError("terrain vertices are not strictly ordered")
        if not math.isclose(vertices[0][0], 0.0, abs_tol=1e-6) or not math.isclose(
            vertices[-1][0], geometry.world_width, abs_tol=1e-6
        ):
            raise TerrainValidationError("terrain does not cover the full world width")

        start, end = geometry.flat_world_bounds
        flat_segment = any(
            math.isclose(left[0], start, abs_tol=1e-6)
            and math.isclose(right[0], end, abs_tol=1e-6)
            and math.isclose(left[1], geometry.flat_height, abs_tol=1e-6)
            and math.isclose(right[1], geometry.flat_height, abs_tol=1e-6)
            for left, right in pairwise(vertices)
        )
        if not flat_segment:
            raise TerrainValidationError(
                "terrain is not level across the assigned zones and leg clearance"
            )

    @staticmethod
    def validate_physics(base_env, geometry: TerrainGeometry) -> None:
        fixtures = tuple(base_env.moon.fixtures)
        if len(fixtures) != len(geometry.vertices):
            raise TerrainValidationError(
                "collision fixtures do not match the terrain geometry"
            )

        base_edge = fixtures[0].shape
        if not np.allclose(
            np.asarray([base_edge.vertex1, base_edge.vertex2], dtype=np.float64),
            np.asarray([(0.0, 0.0), (geometry.world_width, 0.0)]),
            rtol=0,
            atol=1e-5,
        ):
            raise TerrainValidationError("the base ground edge was not preserved")

        expected = np.asarray(
            list(pairwise(geometry.vertices)),
            dtype=np.float64,
        )
        actual = np.asarray(
            [
                (fixture.shape.vertex1, fixture.shape.vertex2)
                for fixture in fixtures[1:]
            ],
            dtype=np.float64,
        )
        if not np.allclose(actual, expected, rtol=0, atol=1e-5):
            raise TerrainValidationError(
                "collision edges do not match the rendered terrain geometry"
            )
