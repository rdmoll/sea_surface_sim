"""Simulation models. Each model exposes ``run(times)``, ``static_fields()`` and ``describe()``."""

from __future__ import annotations

from seasim.config import Config
from seasim.models.linear_waves import LinearWavesModel
from seasim.models.shallow_water import ShallowWaterModel, SimulationError

__all__ = ["LinearWavesModel", "ShallowWaterModel", "SimulationError", "build_model"]


def build_model(cfg: Config) -> ShallowWaterModel | LinearWavesModel:
    if cfg.simulation.model == "shallow_water":
        return ShallowWaterModel(cfg)
    if cfg.simulation.model == "linear_waves":
        return LinearWavesModel(cfg)
    raise AssertionError(f"unhandled model {cfg.simulation.model!r}")
