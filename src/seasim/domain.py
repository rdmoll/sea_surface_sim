"""Grid coordinates, bathymetry and initial conditions.

All 2-D arrays have shape ``(ny, nx)`` and are indexed ``[j, i]`` with ``x``
along axis 1 and ``y`` along axis 0. Cell centres sit at
``x = (i + 0.5) * dx`` and ``y = (j + 0.5) * dy``.
"""

from __future__ import annotations

import numpy as np

from seasim.config import Config, ConfigError, GridConfig


def cell_centres(grid: GridConfig) -> tuple[np.ndarray, np.ndarray]:
    """1-D arrays of cell-centre coordinates (x, y) in metres."""
    x = (np.arange(grid.nx) + 0.5) * grid.dx
    y = (np.arange(grid.ny) + 0.5) * grid.dy
    return x, y


def _mesh(grid: GridConfig) -> tuple[np.ndarray, np.ndarray]:
    x, y = cell_centres(grid)
    return np.meshgrid(x, y)  # each of shape (ny, nx)


def _centre(grid: GridConfig, x0: float | None, y0: float | None) -> tuple[float, float]:
    return (grid.lx / 2 if x0 is None else x0, grid.ly / 2 if y0 is None else y0)


def build_bathymetry(cfg: Config) -> np.ndarray:
    """Still-water depth at cell centres (m, positive down; <= 0 means land)."""
    b, grid = cfg.bathymetry, cfg.grid
    X, Y = _mesh(grid)

    if b.type == "flat":
        return np.full((grid.ny, grid.nx), b.depth)

    if b.type == "slope":
        coord, length = (X, grid.lx) if b.slope_axis == "x" else (Y, grid.ly)
        return b.depth_start + (b.depth_end - b.depth_start) * coord / length

    if b.type == "seamount":
        xc, yc = _centre(grid, b.x0, b.y0)
        r2 = (X - xc) ** 2 + (Y - yc) ** 2
        return b.depth - b.height * np.exp(-r2 / b.radius**2)

    if b.type == "file":
        assert b.file is not None
        path = cfg.resolve_path(b.file)
        try:
            if path.suffix == ".npy":
                depth = np.load(path)
            else:
                depth = np.loadtxt(path, delimiter="," if path.suffix == ".csv" else None)
        except (OSError, ValueError) as exc:
            raise ConfigError(f"cannot read bathymetry file {path}: {exc}") from exc
        depth = np.asarray(depth, dtype=float)
        if depth.shape != (grid.ny, grid.nx):
            raise ConfigError(
                f"bathymetry file {path} has shape {depth.shape}, expected (ny, nx) = {(grid.ny, grid.nx)}"
            )
        if not np.all(np.isfinite(depth)):
            raise ConfigError(f"bathymetry file {path} contains NaN or infinite values")
        return depth

    raise AssertionError(f"unhandled bathymetry type {b.type!r}")


def build_initial_elevation(cfg: Config) -> np.ndarray:
    """Initial sea surface elevation at cell centres (m)."""
    ic, grid = cfg.initial_condition, cfg.grid
    X, Y = _mesh(grid)

    if ic.type == "rest":
        return np.zeros((grid.ny, grid.nx))

    if ic.type == "gaussian":
        xc, yc = _centre(grid, ic.x0, ic.y0)
        r2 = (X - xc) ** 2 + (Y - yc) ** 2
        return ic.amplitude * np.exp(-r2 / ic.radius**2)

    if ic.type == "seiche":
        # Closed basin: cos(m*pi*x/L) modes; periodic domain: cos(2*m*pi*x/L).
        sw = cfg.shallow_water
        kx = (1 if sw.boundary_x == "wall" else 2) * np.pi * ic.mode_x / grid.lx
        ky = (1 if sw.boundary_y == "wall" else 2) * np.pi * ic.mode_y / grid.ly
        return ic.amplitude * np.cos(kx * X) * np.cos(ky * Y)

    raise AssertionError(f"unhandled initial condition type {ic.type!r}")
