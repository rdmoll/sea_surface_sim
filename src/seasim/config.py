"""Loading and validation of the TOML configuration file.

Every user-settable parameter lives in one of the dataclasses below. Unknown
keys and sections are rejected so that typos fail loudly instead of being
silently ignored.
"""

from __future__ import annotations

import logging
import math
import tomllib
import types
from dataclasses import MISSING, dataclass, field, fields
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

log = logging.getLogger(__name__)

EARTH_ROTATION_RATE = 7.2921e-5  # rad/s


class ConfigError(ValueError):
    """Raised when the configuration file is missing values or holds invalid ones."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


# --------------------------------------------------------------------------- sections


@dataclass
class SimulationConfig:
    model: Literal["shallow_water", "linear_waves", "nonlinear_waves"]
    duration: float  # s
    title: str = "Sea surface simulation"
    start_time: datetime = datetime(2000, 1, 1)

    def validate(self) -> None:
        _require(self.duration > 0, "simulation.duration must be > 0")


@dataclass
class OutputConfig:
    file: str = "output.nc"
    interval: float = 60.0  # s
    precision: Literal["float32", "float64"] = "float32"
    compression_level: int = 4  # 0 (off) .. 9
    overwrite: bool = False

    def validate(self) -> None:
        _require(self.interval > 0, "output.interval must be > 0")
        _require(0 <= self.compression_level <= 9, "output.compression_level must be in 0..9")


@dataclass
class GridConfig:
    nx: int
    ny: int
    dx: float  # m
    dy: float  # m

    def validate(self) -> None:
        _require(self.nx >= 1 and self.ny >= 1, "grid.nx and grid.ny must be >= 1")
        _require(self.dx > 0 and self.dy > 0, "grid.dx and grid.dy must be > 0")

    @property
    def lx(self) -> float:
        return self.nx * self.dx

    @property
    def ly(self) -> float:
        return self.ny * self.dy


@dataclass
class PhysicsConfig:
    gravity: float = 9.81  # m/s^2
    rho_water: float = 1025.0  # kg/m^3
    latitude: float | None = None  # deg; if given, f0 = 2*Omega*sin(latitude)
    coriolis_f0: float = 0.0  # 1/s
    beta: float = 0.0  # 1/(m s)

    def validate(self) -> None:
        _require(self.gravity > 0, "physics.gravity must be > 0")
        _require(self.rho_water > 0, "physics.rho_water must be > 0")
        if self.latitude is not None:
            _require(-90 <= self.latitude <= 90, "physics.latitude must be in [-90, 90]")
            _require(
                self.coriolis_f0 == 0.0,
                "give either physics.latitude or physics.coriolis_f0, not both",
            )

    @property
    def f0(self) -> float:
        if self.latitude is not None:
            return 2.0 * EARTH_ROTATION_RATE * math.sin(math.radians(self.latitude))
        return self.coriolis_f0


@dataclass
class ShallowWaterConfig:
    nonlinear: bool = True
    time_scheme: Literal["rk3", "rk4"] = "rk4"
    dt: float | None = None  # s; omit for automatic choice from cfl
    cfl: float = 0.5
    quadratic_drag: float = 2.5e-3  # dimensionless bottom drag coefficient
    linear_drag: float = 0.0  # 1/s
    viscosity: float = 0.0  # m^2/s, horizontal eddy viscosity
    min_depth: float = 0.5  # m; cells with shallower still-water depth are land
    boundary_x: Literal["wall", "periodic"] = "wall"
    boundary_y: Literal["wall", "periodic"] = "wall"
    sponge_width: int = 0  # cells
    sponge_rate: float = 1.0e-3  # 1/s, maximum damping rate at the boundary
    sponge_sides: list[Literal["west", "east", "south", "north"]] = field(
        default_factory=lambda: ["west", "east", "south", "north"]
    )

    def validate(self) -> None:
        _require(self.dt is None or self.dt > 0, "shallow_water.dt must be > 0")
        _require(0 < self.cfl <= 1.0, "shallow_water.cfl must be in (0, 1]")
        _require(self.quadratic_drag >= 0, "shallow_water.quadratic_drag must be >= 0")
        _require(self.linear_drag >= 0, "shallow_water.linear_drag must be >= 0")
        _require(self.viscosity >= 0, "shallow_water.viscosity must be >= 0")
        _require(self.min_depth > 0, "shallow_water.min_depth must be > 0")
        _require(self.sponge_width >= 0, "shallow_water.sponge_width must be >= 0")
        _require(self.sponge_rate >= 0, "shallow_water.sponge_rate must be >= 0")


@dataclass
class BathymetryConfig:
    """Still-water depth, positive downward. Negative depth means land."""

    type: Literal["flat", "slope", "seamount", "file"] = "flat"
    depth: float = 50.0  # m (flat, and background depth of seamount)
    depth_start: float = 100.0  # m (slope: depth at x=0 or y=0)
    depth_end: float = 10.0  # m (slope: depth at x=Lx or y=Ly)
    slope_axis: Literal["x", "y"] = "x"
    height: float = 0.0  # m (seamount height above the sea floor)
    x0: float | None = None  # m (seamount centre; default: domain centre)
    y0: float | None = None
    radius: float = 10.0e3  # m (seamount e-folding radius)
    file: str | None = None  # .npy, .csv or .txt array of shape (ny, nx)

    def validate(self) -> None:
        if self.type == "flat":
            _require(self.depth > 0, "bathymetry.depth must be > 0 for a flat bottom")
        if self.type == "seamount":
            _require(self.radius > 0, "bathymetry.radius must be > 0")
        if self.type == "file":
            _require(bool(self.file), "bathymetry.file is required when type = 'file'")


@dataclass
class InitialConditionConfig:
    type: Literal["rest", "gaussian", "seiche"] = "rest"
    amplitude: float = 1.0  # m
    x0: float | None = None  # m (gaussian centre; default: domain centre)
    y0: float | None = None
    radius: float = 10.0e3  # m (gaussian e-folding radius)
    mode_x: int = 1  # seiche mode numbers
    mode_y: int = 0

    def validate(self) -> None:
        _require(self.radius > 0, "initial_condition.radius must be > 0")
        _require(
            self.mode_x >= 0 and self.mode_y >= 0,
            "initial_condition.mode_x / mode_y must be >= 0",
        )


@dataclass
class WindConfig:
    u10: float = 0.0  # m/s, eastward (+x) wind at 10 m
    v10: float = 0.0  # m/s, northward (+y) wind at 10 m
    drag_coefficient: float = 1.3e-3
    rho_air: float = 1.225  # kg/m^3
    ramp_time: float = 0.0  # s; wind is ramped up smoothly over this time

    def validate(self) -> None:
        _require(self.drag_coefficient >= 0, "wind.drag_coefficient must be >= 0")
        _require(self.rho_air > 0, "wind.rho_air must be > 0")
        _require(self.ramp_time >= 0, "wind.ramp_time must be >= 0")


@dataclass
class SeaStateConfig:
    """Sea state shared by the wave models: a JONSWAP spectrum or a regular wave train."""

    spectrum: Literal["jonswap", "regular"] = "jonswap"
    hs: float = 1.0  # m, significant wave height (jonswap)
    amplitude: float = 0.5  # m, first-harmonic amplitude (regular)
    tp: float = 8.0  # s, peak period (jonswap) or wave period (regular)
    gamma: float = 3.3  # JONSWAP peak enhancement (1 = Pierson-Moskowitz)
    direction: float = 0.0  # deg, direction waves travel TOWARD, counter-clockwise from +x
    spreading: float = 10.0  # s in cos^(2s)(theta/2) directional spreading (jonswap)
    depth: float | None = None  # m, uniform water depth; omit for infinitely deep water
    seed: int | None = None  # random seed for the wave phases (jonswap)

    _section = "linear_waves"

    def validate(self) -> None:
        sec = self._section
        _require(self.hs > 0, f"{sec}.hs must be > 0")
        _require(self.amplitude > 0, f"{sec}.amplitude must be > 0")
        _require(self.tp > 0, f"{sec}.tp must be > 0")
        _require(self.gamma >= 1, f"{sec}.gamma must be >= 1")
        _require(0 <= self.spreading <= 150, f"{sec}.spreading must be in [0, 150]")
        _require(self.depth is None or self.depth > 0, f"{sec}.depth must be > 0 (omit it for deep water)")


@dataclass
class LinearWavesConfig(SeaStateConfig):
    _section = "linear_waves"


@dataclass
class NonlinearWavesConfig(SeaStateConfig):
    order: int = 3  # HOS nonlinear order M (1 = linear)
    dt: float | None = None  # s; omit for tp / 32
    ramp_time: float = 0.0  # s; nonlinear terms are switched on smoothly over this time
    dealias_fraction: float | None = None  # kept fraction of the Nyquist wavenumber; default 2/(order+1)

    _section = "nonlinear_waves"

    def validate(self) -> None:
        super().validate()
        _require(1 <= self.order <= 8, "nonlinear_waves.order must be in 1..8")
        _require(self.dt is None or self.dt > 0, "nonlinear_waves.dt must be > 0")
        _require(self.ramp_time >= 0, "nonlinear_waves.ramp_time must be >= 0")
        _require(
            self.dealias_fraction is None or 0 < self.dealias_fraction <= 1,
            "nonlinear_waves.dealias_fraction must be in (0, 1]",
        )

    @property
    def kept_fraction(self) -> float:
        return self.dealias_fraction if self.dealias_fraction is not None else min(1.0, 2.0 / (self.order + 1))


# --------------------------------------------------------------------------- top level

_SECTIONS: dict[str, type] = {
    "simulation": SimulationConfig,
    "output": OutputConfig,
    "grid": GridConfig,
    "physics": PhysicsConfig,
    "shallow_water": ShallowWaterConfig,
    "bathymetry": BathymetryConfig,
    "initial_condition": InitialConditionConfig,
    "wind": WindConfig,
    "linear_waves": LinearWavesConfig,
    "nonlinear_waves": NonlinearWavesConfig,
}
_REQUIRED_SECTIONS = ("simulation", "grid")
_MODEL_SECTIONS = {
    "shallow_water": {"shallow_water", "bathymetry", "initial_condition", "wind"},
    "linear_waves": {"linear_waves"},
    "nonlinear_waves": {"nonlinear_waves"},
}


@dataclass
class Config:
    simulation: SimulationConfig
    grid: GridConfig
    output: OutputConfig = field(default_factory=OutputConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    shallow_water: ShallowWaterConfig = field(default_factory=ShallowWaterConfig)
    bathymetry: BathymetryConfig = field(default_factory=BathymetryConfig)
    initial_condition: InitialConditionConfig = field(default_factory=InitialConditionConfig)
    wind: WindConfig = field(default_factory=WindConfig)
    linear_waves: LinearWavesConfig = field(default_factory=LinearWavesConfig)
    nonlinear_waves: NonlinearWavesConfig = field(default_factory=NonlinearWavesConfig)
    # Not user settable:
    base_dir: Path = field(default_factory=Path.cwd)  # relative paths resolve against this
    source_text: str = ""  # raw TOML, embedded in the output for reproducibility

    def resolve_path(self, path: str | Path) -> Path:
        p = Path(path).expanduser()
        return p if p.is_absolute() else self.base_dir / p

    @property
    def n_outputs(self) -> int:
        """Number of output intervals (the initial state is written in addition)."""
        return round(self.simulation.duration / self.output.interval)

    def validate(self) -> None:
        for name in _SECTIONS:
            getattr(self, name).validate()
        ratio = self.simulation.duration / self.output.interval
        _require(
            abs(ratio - round(ratio)) < 1e-9 * max(1.0, ratio) and round(ratio) >= 1,
            "simulation.duration must be a positive integer multiple of output.interval",
        )
        if self.simulation.model in ("linear_waves", "nonlinear_waves"):
            _require(
                self.grid.nx >= 2 and self.grid.ny >= 2,
                f"the {self.simulation.model} model needs grid.nx and grid.ny >= 2",
            )
        if self.simulation.model == "shallow_water":
            sw = self.shallow_water
            for side in sw.sponge_sides if sw.sponge_width else ():
                x_side = side in ("west", "east")
                boundary = sw.boundary_x if x_side else sw.boundary_y
                _require(
                    boundary == "wall",
                    f"shallow_water.sponge_sides: the {side} side is periodic; sponges need wall boundaries",
                )
                _require(
                    sw.sponge_width < (self.grid.nx if x_side else self.grid.ny),
                    "shallow_water.sponge_width is larger than the grid",
                )


def load_config(path: str | Path) -> Config:
    """Read, parse and validate a TOML configuration file."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read configuration file {path}: {exc}") from exc
    return parse_config(text, base_dir=path.resolve().parent)


def parse_config(text: str, base_dir: str | Path | None = None) -> Config:
    """Parse and validate configuration from a TOML string."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML: {exc}") from exc

    unknown = set(data) - set(_SECTIONS)
    _require(not unknown, f"unknown section(s): {', '.join(sorted(unknown))}")
    for name in _REQUIRED_SECTIONS:
        _require(name in data, f"missing required section [{name}]")

    sections = {name: _build(cls, data[name], name) for name, cls in _SECTIONS.items() if name in data}
    cfg = Config(**sections, base_dir=Path(base_dir) if base_dir else Path.cwd(), source_text=text)
    cfg.validate()

    unused = (set(data) & set().union(*_MODEL_SECTIONS.values())) - _MODEL_SECTIONS[cfg.simulation.model]
    for name in sorted(unused):
        log.warning("section [%s] is ignored by the %s model", name, cfg.simulation.model)
    return cfg


# --------------------------------------------------------------------------- helpers


def _build(cls: type, table: Any, section: str) -> Any:
    _require(isinstance(table, dict), f"[{section}] must be a table")
    known = {f.name for f in fields(cls)}
    unknown = set(table) - known
    _require(not unknown, f"unknown key(s) in [{section}]: {', '.join(sorted(unknown))}")
    hints = get_type_hints(cls)
    kwargs = {key: _coerce(value, hints[key], f"{section}.{key}") for key, value in table.items()}
    missing = [
        f.name
        for f in fields(cls)
        if f.name not in kwargs and f.default is MISSING and f.default_factory is MISSING
    ]
    _require(not missing, f"missing required key(s) in [{section}]: {', '.join(missing)}")
    return cls(**kwargs)


def _coerce(value: Any, tp: Any, where: str) -> Any:
    origin = get_origin(tp)
    if origin in (Union, types.UnionType):
        options = [a for a in get_args(tp) if a is not type(None)]
        first_error: ConfigError | None = None
        for option in options:
            try:
                return _coerce(value, option, where)
            except ConfigError as exc:
                first_error = first_error or exc
        assert first_error is not None
        raise first_error
    if origin is Literal:
        allowed = get_args(tp)
        _require(value in allowed, f"{where} must be one of {', '.join(map(repr, allowed))}, got {value!r}")
        return value
    if origin is list:
        _require(isinstance(value, list), f"{where} must be a list, got {value!r}")
        (item_type,) = get_args(tp)
        return [_coerce(item, item_type, f"{where}[{i}]") for i, item in enumerate(value)]
    if tp is bool:
        _require(isinstance(value, bool), f"{where} must be true or false, got {value!r}")
        return value
    if tp is int:
        _require(
            isinstance(value, int) and not isinstance(value, bool),
            f"{where} must be an integer, got {value!r}",
        )
        return value
    if tp is float:
        _require(
            isinstance(value, (int, float)) and not isinstance(value, bool),
            f"{where} must be a number, got {value!r}",
        )
        _require(math.isfinite(value), f"{where} must be finite")
        return float(value)
    if tp is str:
        _require(isinstance(value, str), f"{where} must be a string, got {value!r}")
        return value
    if tp is datetime:
        if isinstance(value, datetime):
            return value.replace(tzinfo=None)
        if isinstance(value, date):
            return datetime.combine(value, time())
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value).replace(tzinfo=None)
            except ValueError:
                pass
        raise ConfigError(f"{where} must be a date-time such as 2000-01-01T00:00:00, got {value!r}")
    raise TypeError(f"unsupported config field type {tp!r} for {where}")  # programming error
