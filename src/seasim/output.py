"""NetCDF4 (CF conventions) writer for simulation results.

NetCDF4 is used rather than bare HDF5: results are gridded fields on shared
x / y / time axes, which NetCDF describes natively (dimensions, coordinate
variables, units, CF metadata) and which tools such as xarray, ncview,
Panoply, CDO and QGIS read directly. NetCDF4 files are HDF5 files
underneath, so they can still be opened with h5py.

Records are appended along an unlimited ``time`` dimension and flushed after
every write, so a run that stops early leaves a readable partial file.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from types import TracebackType

import netCDF4
import numpy as np

from seasim.config import Config
from seasim.domain import cell_centres

VARIABLE_ATTRS: dict[str, dict[str, str]] = {
    # 2-D time-dependent fields
    "eta": {
        "long_name": "sea surface elevation above still water level",
        "standard_name": "sea_surface_height_above_mean_sea_level",
        "units": "m",
    },
    "u": {"long_name": "eastward (x) water velocity", "units": "m s-1"},
    "v": {"long_name": "northward (y) water velocity", "units": "m s-1"},
    "w": {"long_name": "upward surface velocity", "units": "m s-1"},
    # static fields
    "depth": {"long_name": "still-water depth (positive down; negative is land)", "units": "m"},
    "land_mask": {"long_name": "land mask", "flag_values": "0 1", "flag_meanings": "water land"},
    # scalar time series
    "volume_anomaly": {"long_name": "domain-integrated elevation (volume anomaly)", "units": "m3"},
    "energy": {"long_name": "total (potential + kinetic) energy", "units": "J"},
    "energy_density": {"long_name": "mean wave energy per unit surface area", "units": "J m-2"},
    "eta_max": {"long_name": "maximum sea surface elevation", "units": "m"},
    "eta_min": {"long_name": "minimum sea surface elevation", "units": "m"},
    "speed_max": {"long_name": "maximum depth-averaged current speed", "units": "m s-1"},
    "hs_estimate": {"long_name": "significant wave height estimated as 4*std(eta)", "units": "m"},
}

_MODEL_NOTES = {
    "shallow_water": "u and v are depth-averaged velocities interpolated to cell centres.",
    "linear_waves": "u, v and w are linear-theory orbital velocities at the mean water surface.",
    "nonlinear_waves": "u, v and w are water velocities at the (moving) free surface, from the HOS solution.",
}


class NetCDFWriter:
    def __init__(self, path: str | Path, cfg: Config, static: dict[str, np.ndarray], overwrite: bool = False):
        self.path = Path(path)
        if self.path.exists() and not overwrite:
            raise FileExistsError(f"{self.path} exists; set output.overwrite = true or pass --overwrite")
        self.path.parent.mkdir(parents=True, exist_ok=True)

        out = cfg.output
        self.dtype = np.float32 if out.precision == "float32" else np.float64
        self._compress = {"zlib": out.compression_level > 0, "complevel": out.compression_level or 1}
        self.nc = netCDF4.Dataset(self.path, "w", format="NETCDF4")
        self._index = 0

        from seasim import __version__

        nc = self.nc
        nc.title = cfg.simulation.title
        nc.Conventions = "CF-1.8"
        nc.source = f"seasim {__version__}, model: {cfg.simulation.model}"
        nc.model = cfg.simulation.model
        nc.comment = _MODEL_NOTES[cfg.simulation.model]
        nc.history = f"{dt.datetime.now(dt.UTC).isoformat(timespec='seconds')} created by seasim"
        nc.configuration_toml = cfg.source_text  # full input, for reproducibility

        grid = cfg.grid
        nc.createDimension("time", None)
        nc.createDimension("y", grid.ny)
        nc.createDimension("x", grid.nx)

        t = nc.createVariable("time", "f8", ("time",))
        t.units = f"seconds since {cfg.simulation.start_time.isoformat(sep=' ')}"
        t.standard_name = "time"
        t.calendar = "standard"
        t.axis = "T"

        x, y = cell_centres(grid)
        for name, values in (("x", x), ("y", y)):
            var = nc.createVariable(name, "f8", (name,))
            var.units = "m"
            var.axis = name.upper()
            var.long_name = f"{name} coordinate of cell centre"
            var.standard_name = f"projection_{name}_coordinate"
            var[:] = values

        for name, values in static.items():
            dtype = values.dtype if np.issubdtype(values.dtype, np.integer) else self.dtype
            var = nc.createVariable(name, dtype, ("y", "x"), **self._compress)
            var.setncatts(VARIABLE_ATTRS.get(name, {}))
            var[:] = values

    def _variable(self, name: str, dims: tuple[str, ...]) -> netCDF4.Variable:
        if name not in self.nc.variables:
            chunks = (1, *[len(self.nc.dimensions[d]) for d in dims[1:]]) if len(dims) > 1 else None
            var = self.nc.createVariable(
                name, self.dtype, dims, chunksizes=chunks, fill_value=np.nan, **self._compress
            )
            var.setncatts(VARIABLE_ATTRS.get(name, {}))
        return self.nc.variables[name]

    def write(self, t: float, fields: dict[str, np.ndarray], scalars: dict[str, float]) -> None:
        i = self._index
        self.nc.variables["time"][i] = t
        for name, values in fields.items():
            self._variable(name, ("time", "y", "x"))[i, :, :] = values
        for name, value in scalars.items():
            self._variable(name, ("time",))[i] = value
        self._index += 1
        self.nc.sync()

    def close(self) -> None:
        if self.nc.isopen():
            self.nc.close()

    def __enter__(self) -> NetCDFWriter:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()
