"""Simulation models. Each model exposes ``run(times)``, ``static_fields()`` and ``describe()``."""

from __future__ import annotations

from seasim.config import Config
from seasim.models.linear_waves import LinearWavesModel
from seasim.models.nonlinear_waves import NonlinearWavesModel
from seasim.models.shallow_water import ShallowWaterModel, SimulationError

__all__ = ["LinearWavesModel", "NonlinearWavesModel", "ShallowWaterModel", "SimulationError", "build_model"]


def build_model(cfg: Config) -> ShallowWaterModel | LinearWavesModel | NonlinearWavesModel:
    if cfg.simulation.model == "shallow_water":
        return ShallowWaterModel(cfg)
    if cfg.simulation.model == "linear_waves":
        return LinearWavesModel(cfg)
    if cfg.simulation.model == "nonlinear_waves":
        return NonlinearWavesModel(cfg)
    raise AssertionError(f"unhandled model {cfg.simulation.model!r}")
