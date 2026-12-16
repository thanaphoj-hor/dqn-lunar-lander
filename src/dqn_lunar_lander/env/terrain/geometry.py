from dataclasses import dataclass

Point = tuple[float, float]


class TerrainValidationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class TerrainGeometry:
    vertices: tuple[Point, ...]
    flat_world_bounds: tuple[float, float]
    flat_height: float
    world_width: float


def observation_x_to_world(x: float, world_width: float) -> float:
    return (x + 1.0) * world_width / 2.0
