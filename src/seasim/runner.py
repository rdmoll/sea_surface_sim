"""Run a configured simulation and write its results."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from seasim.config import Config
from seasim.models import build_model
from seasim.output import NetCDFWriter

log = logging.getLogger(__name__)


def output_times(cfg: Config) -> list[float]:
    """Output times in seconds, including the initial state at t = 0."""
    return [i * cfg.output.interval for i in range(cfg.n_outputs + 1)]


def run(cfg: Config, output_file: str | Path | None = None, overwrite: bool | None = None) -> Path:
    """Run the simulation described by ``cfg`` and return the path of the NetCDF result file.

    ``output_file`` and ``overwrite`` override ``[output] file`` / ``overwrite`` when given.
    A relative ``output_file`` is taken relative to the current directory; the
    configured one relative to the configuration file.
    """
    path = Path(output_file) if output_file is not None else cfg.resolve_path(cfg.output.file)
    overwrite = cfg.output.overwrite if overwrite is None else overwrite
    if path.exists() and not overwrite:  # fail before spending time on the run
        raise FileExistsError(f"{path} exists; set output.overwrite = true or pass --overwrite")

    model = build_model(cfg)
    log.info("model: %s, grid %d x %d", model.name, cfg.grid.nx, cfg.grid.ny)
    for line in model.describe():
        log.info("  %s", line)

    times = output_times(cfg)
    start = time.perf_counter()
    report_every = max(1, len(times) // 10)
    with NetCDFWriter(path, cfg, model.static_fields(), overwrite=overwrite) as writer:
        for n, (t, fields, scalars) in enumerate(model.run(times)):
            writer.write(t, fields, scalars)
            if n % report_every == 0 or n == len(times) - 1:
                log.info(
                    "t = %10.1f s  (%3.0f%%)  eta range [%.3g, %.3g] m  [%.1f s elapsed]",
                    t,
                    100 * n / max(1, len(times) - 1),
                    scalars["eta_min"],
                    scalars["eta_max"],
                    time.perf_counter() - start,
                )
    log.info("wrote %d output records to %s", len(times), path)
    return path
