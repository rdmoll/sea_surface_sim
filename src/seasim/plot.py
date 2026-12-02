"""Plots of seasim NetCDF results (requires matplotlib: ``pip install -e ".[plot]"``).

Plot kinds
----------
``map``        sea surface elevation at chosen times (with current arrows for shallow water)
``speed``      current speed at chosen times (shallow water)
``timeseries`` the scalar diagnostics, one panel per quantity
``hovmoller``  elevation along x versus time, at a fixed y
``points``     elevation time series at probe locations
``animation``  elevation over the whole run, as .gif (or .mp4 when ffmpeg is available)

Colour use: elevation is diverging (blue below / red above still water, neutral
gray at zero) with limits symmetric about zero and shared across times; speed
is a one-hue sequential ramp from zero; probe series take categorical colours in
a fixed order.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import netCDF4
import numpy as np

# ----------------------------------------------------------------------------- palette
SURFACE = "#ffffff"
INK = "#191919"  # primary text
INK_2 = "#666666"  # axis ticks/titles, legend, subtitles
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
LAND = "#a6a6a6"  # neutral, clearly darker than the diverging midpoint
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
# Blue (below still water) <-> gray midpoint <-> red (above); arms matched in lightness.
DIVERGING = ["#0e3d7e", "#2370cd", "#6aabf1", "#b6d5f8", "#efefef", "#f6c1bd", "#f08482", "#d1393a", "#7a1618"]

ALL_KINDS = ("map", "speed", "timeseries", "hovmoller", "points", "animation")
DEFAULT_KINDS = ("map", "speed", "timeseries", "hovmoller", "points")

_DIAGNOSTICS = ("eta_max", "eta_min", "speed_max", "volume_anomaly", "energy", "hs_estimate", "energy_density")


def _mpl():
    try:
        import matplotlib
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError('plotting needs matplotlib: pip install -e ".[plot]"') from exc
    return matplotlib


def _apply_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.size": 10,
            "text.color": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titlelocation": "left",
            "axes.labelcolor": INK_2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "legend.frameon": False,
            "legend.labelcolor": INK_2,
        }
    )


def _diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("seasim_diverging", DIVERGING).with_extremes(bad=LAND)


def _sequential_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("seasim_sequential", SEQUENTIAL).with_extremes(bad=LAND)


# ----------------------------------------------------------------------------- data


@dataclass
class Results:
    """A seasim result file, read lazily."""

    path: Path
    nc: netCDF4.Dataset

    @classmethod
    def open(cls, path: str | Path) -> Results:
        path = Path(path)
        nc = netCDF4.Dataset(path)
        if "eta" not in nc.variables or "time" not in nc.variables:
            nc.close()
            raise ValueError(f"{path} is not a seasim result file (no 'eta' / 'time' variables)")
        return cls(path, nc)

    def close(self) -> None:
        self.nc.close()

    @property
    def title(self) -> str:
        return getattr(self.nc, "title", self.path.stem)

    @property
    def model(self) -> str:
        return getattr(self.nc, "model", "")

    @property
    def time(self) -> np.ndarray:
        return np.asarray(self.nc["time"][:], dtype=float)

    @property
    def x(self) -> np.ndarray:
        return np.asarray(self.nc["x"][:], dtype=float)

    @property
    def y(self) -> np.ndarray:
        return np.asarray(self.nc["y"][:], dtype=float)

    def has(self, name: str) -> bool:
        return name in self.nc.variables

    def field(self, name: str, index: int) -> np.ma.MaskedArray:
        return np.ma.masked_invalid(self.nc[name][index])

    def speed(self, index: int) -> np.ma.MaskedArray:
        return np.ma.sqrt(self.field("u", index) ** 2 + self.field("v", index) ** 2)

    def abs_max(self, name: str) -> float:
        """Largest |value| of a field over all times (for shared colour limits)."""
        if name == "speed" and self.has("speed_max"):
            return float(np.nanmax(self.nc["speed_max"][:]))
        if name == "eta" and self.has("eta_max") and self.has("eta_min"):
            return float(max(np.nanmax(self.nc["eta_max"][:]), -np.nanmin(self.nc["eta_min"][:])))
        values = [float(np.ma.max(np.ma.abs(self.speed(i) if name == "speed" else self.field(name, i))))
                  for i in range(len(self.time))]
        return max(values)

    def time_index(self, t: float) -> int:
        return int(np.argmin(np.abs(self.time - t)))


# ----------------------------------------------------------------------------- formatting


@dataclass(frozen=True)
class _Unit:
    scale: float
    label: str


def _time_unit(t_max: float) -> _Unit:
    if t_max >= 2 * 86400:
        return _Unit(86400.0, "days")
    if t_max >= 3 * 3600:
        return _Unit(3600.0, "hours")
    if t_max >= 3 * 60:
        return _Unit(60.0, "min")
    return _Unit(1.0, "s")


def _length_unit(extent: float) -> _Unit:
    return _Unit(1000.0, "km") if extent >= 5000 else _Unit(1.0, "m")


def _fmt_time(t: float, unit: _Unit) -> str:
    value = t / unit.scale
    text = f"{value:.0f}" if abs(value - round(value)) < 1e-9 else f"{value:.3g}"
    return f"{text} {unit.label}"


def _nice(value: float) -> float:
    """Round down to 1, 2 or 5 times a power of ten (for reference arrows)."""
    if value <= 0:
        return 0.0
    exponent = math.floor(math.log10(value))
    base = value / 10**exponent
    return (5 if base >= 5 else 2 if base >= 2 else 1) * 10**exponent



def _pretty_units(units: str) -> str:
    """CF unit strings ("m s-1", "J m-2", "m3") in the usual printed form."""
    return {"m s-1": "m/s", "J m-2": "J/m²", "m3": "m³"}.get(units, units)


# ----------------------------------------------------------------------------- plots


class Plotter:
    def __init__(self, results: Results, points: Sequence[tuple[float, float]] = ()):
        _mpl()
        _apply_style()
        self.r = results
        self.points = list(points)
        if len(self.points) > len(SERIES):
            raise ValueError(f"at most {len(SERIES)} probe points can be told apart by colour")
        self.tu = _time_unit(float(self.r.time.max()))
        self.lu = _length_unit(max(self.r.x.max(), self.r.y.max()))
        self._eta_lim = None
        self._speed_lim = None

    # -- helpers
    @property
    def eta_lim(self) -> float:
        if self._eta_lim is None:
            self._eta_lim = self.r.abs_max("eta") or 1e-12
        return self._eta_lim

    @property
    def speed_lim(self) -> float:
        if self._speed_lim is None:
            self._speed_lim = self.r.abs_max("speed") or 1e-12
        return self._speed_lim

    def _figsize_for_map(self) -> tuple[float, float]:
        aspect = (self.r.y.max() + self.r.y.min()) / (self.r.x.max() + self.r.x.min())
        width = 8.0
        return width, min(9.0, max(3.2, width * aspect * 0.85 + 1.0))

    def _map_axes(self, ax) -> None:
        ax.set_aspect("equal")
        ax.set_xlabel(f"x ({self.lu.label})")
        ax.set_ylabel(f"y ({self.lu.label})")
        for spine in ax.spines.values():
            spine.set_visible(False)

    def _edges(self, centres: np.ndarray) -> np.ndarray:
        d = centres[1] - centres[0] if len(centres) > 1 else 2 * centres[0]
        return np.concatenate([[centres[0] - d / 2], centres + d / 2]) / self.lu.scale

    def _land_legend(self, ax) -> None:
        from matplotlib.patches import Patch

        if self.r.has("land_mask") and np.any(self.r.nc["land_mask"][:]):
            ax.legend(handles=[Patch(facecolor=LAND, label="Land")], loc="upper left",
                      bbox_to_anchor=(0.0, -0.12), ncols=1, handlelength=1.2)

    def _mark_points(self, ax) -> None:
        for n, (px, py) in enumerate(self.points):
            ax.plot(px / self.lu.scale, py / self.lu.scale, "o", ms=8, color=SERIES[n],
                    markeredgecolor=SURFACE, markeredgewidth=2, zorder=5)
            ax.annotate(f"P{n + 1}", (px / self.lu.scale, py / self.lu.scale), xytext=(6, 6),
                        textcoords="offset points", color=INK, fontsize=9, zorder=6)

    def _eta_mesh(self, ax, index: int):
        return ax.pcolormesh(
            self._edges(self.r.x), self._edges(self.r.y), self.r.field("eta", index),
            cmap=_diverging_cmap(), vmin=-self.eta_lim, vmax=self.eta_lim, shading="flat",
        )

    def _quiver(self, ax, index: int) -> None:
        u, v = self.r.field("u", index), self.r.field("v", index)
        speed_max = float(np.ma.max(np.ma.sqrt(u**2 + v**2)))
        if not speed_max > 0:
            return
        nx, ny = len(self.r.x), len(self.r.y)
        step = max(1, round(max(nx, ny) / 25))
        sl = (slice(step // 2, None, step), slice(step // 2, None, step))
        X, Y = np.meshgrid(self.r.x / self.lu.scale, self.r.y / self.lu.scale)
        ref = _nice(speed_max)
        # Longest arrow ~ 1.1 arrow spacings long.
        spacing = step * (self.r.x[1] - self.r.x[0]) / self.lu.scale if nx > 1 else 1.0
        q = ax.quiver(X[sl], Y[sl], u[sl], v[sl], color=INK, width=0.0025, headwidth=4,
                      scale=speed_max / (1.1 * spacing), scale_units="xy", angles="xy", zorder=3)
        ax.quiverkey(q, 1.0, -0.12, ref, f"{ref:g} m/s current", labelpos="W", coordinates="axes",
                     color=INK, labelcolor=INK_2, fontproperties={"size": 9})

    # -- plot kinds
    def map(self, index: int):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=self._figsize_for_map(), layout="constrained")
        mesh = self._eta_mesh(ax, index)
        shallow = self.r.model == "shallow_water" and self.r.has("u")
        if shallow:
            self._quiver(ax, index)
        self._mark_points(ax)
        self._map_axes(ax)
        t = self.r.time[index]
        ax.set_title(f"Sea surface elevation at t = {_fmt_time(t, self.tu)}")
        fig.suptitle(self.r.title, x=0.02, ha="left", color=INK_2, fontsize=9)
        cb = fig.colorbar(mesh, ax=ax, shrink=0.85, pad=0.02)
        cb.set_label("Elevation above still water (m)", color=INK_2)
        cb.outline.set_visible(False)
        self._land_legend(ax)
        return fig

    def speed(self, index: int):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=self._figsize_for_map(), layout="constrained")
        mesh = ax.pcolormesh(self._edges(self.r.x), self._edges(self.r.y), self.r.speed(index),
                             cmap=_sequential_cmap(), vmin=0.0, vmax=self.speed_lim, shading="flat")
        self._mark_points(ax)
        self._map_axes(ax)
        kind = "Depth-averaged current speed" if self.r.model == "shallow_water" else "Surface orbital speed"
        ax.set_title(f"{kind} at t = {_fmt_time(self.r.time[index], self.tu)}")
        fig.suptitle(self.r.title, x=0.02, ha="left", color=INK_2, fontsize=9)
        cb = fig.colorbar(mesh, ax=ax, shrink=0.85, pad=0.02)
        cb.set_label("Speed (m/s)", color=INK_2)
        cb.outline.set_visible(False)
        self._land_legend(ax)
        return fig

    def timeseries(self):
        import matplotlib.pyplot as plt

        names = [n for n in _DIAGNOSTICS if self.r.has(n)]
        if not names:
            raise ValueError("the file has no scalar diagnostics")
        t = self.r.time / self.tu.scale
        fig, axes = plt.subplots(len(names), 1, figsize=(8, 1.9 * len(names) + 0.6), sharex=True,
                                 layout="constrained", squeeze=False)
        for ax, name in zip(axes[:, 0], names):
            var = self.r.nc[name]
            ax.plot(t, var[:], color=SERIES[0])
            ax.set_title(var.long_name[:1].upper() + var.long_name[1:], fontsize=10)
            ax.set_ylabel(_pretty_units(getattr(var, "units", "")))
            ax.grid(axis="y")
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)
        axes[-1, 0].set_xlabel(f"Time ({self.tu.label})")
        fig.suptitle(f"{self.r.title}: diagnostics", x=0.02, ha="left", color=INK, fontsize=11)
        return fig

    def hovmoller(self, y: float | None = None):
        import matplotlib.pyplot as plt

        y = float(self.r.y[len(self.r.y) // 2]) if y is None else y
        j = int(np.argmin(np.abs(self.r.y - y)))
        eta = np.ma.masked_invalid(self.r.nc["eta"][:, j, :])
        t_edges = self.r.time / self.tu.scale
        if len(t_edges) > 1:
            dt = np.diff(t_edges)
            t_edges = np.concatenate([[t_edges[0] - dt[0] / 2], t_edges[:-1] + dt / 2, [t_edges[-1] + dt[-1] / 2]])
        else:
            t_edges = np.array([-0.5, 0.5])
        fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
        mesh = ax.pcolormesh(self._edges(self.r.x), t_edges, eta, cmap=_diverging_cmap(),
                             vmin=-self.eta_lim, vmax=self.eta_lim, shading="flat")
        ax.set_xlabel(f"x ({self.lu.label})")
        ax.set_ylabel(f"Time ({self.tu.label})")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"Sea surface elevation along y = {self.r.y[j] / self.lu.scale:.4g} {self.lu.label}")
        fig.suptitle(self.r.title, x=0.02, ha="left", color=INK_2, fontsize=9)
        cb = fig.colorbar(mesh, ax=ax, shrink=0.85, pad=0.02)
        cb.set_label("Elevation above still water (m)", color=INK_2)
        cb.outline.set_visible(False)
        return fig

    def probe_series(self):
        import matplotlib.pyplot as plt

        if not self.points:
            raise ValueError("no probe points given (use --point X,Y)")
        t = self.r.time / self.tu.scale
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        finals = []
        for n, (px, py) in enumerate(self.points):
            i = int(np.argmin(np.abs(self.r.x - px)))
            j = int(np.argmin(np.abs(self.r.y - py)))
            series = np.ma.masked_invalid(self.r.nc["eta"][:, j, i])
            if series.mask.all():
                raise ValueError(f"probe point P{n + 1} ({px:g}, {py:g}) is on land")
            label = (f"P{n + 1} ({self.r.x[i] / self.lu.scale:.4g}, "
                     f"{self.r.y[j] / self.lu.scale:.4g}) {self.lu.label}")
            ax.plot(t, series, color=SERIES[n], label=label)
            finals.append((float(series[-1]), f"P{n + 1}"))
        # Direct end labels supplement the legend when there are few series and they don't collide.
        span = float(np.diff(ax.get_ylim())[0])
        ends = sorted(v for v, _ in finals)
        if len(finals) <= 4 and all(b - a > 0.06 * span for a, b in zip(ends, ends[1:])):
            for value, name in finals:
                ax.annotate(name, (t[-1], value), xytext=(6, 0), textcoords="offset points",
                            va="center", color=INK, fontsize=9, annotation_clip=False)
        ax.axhline(0, color=AXIS, linewidth=0.8, zorder=0)
        ax.grid(axis="y")
        ax.set_xlabel(f"Time ({self.tu.label})")
        ax.set_ylabel("Elevation (m)")
        ax.set_title("Sea surface elevation at probe points")
        fig.suptitle(self.r.title, x=0.02, ha="left", color=INK_2, fontsize=9)
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.18), ncols=min(3, len(self.points)))
        return fig

    def animation(self, path: Path, fps: float = 10.0) -> Path:
        import matplotlib.pyplot as plt
        from matplotlib import animation

        fig = self.map(0)
        ax = fig.axes[0]
        mesh = ax.collections[0]
        quiver = next((c for c in ax.collections if c.__class__.__name__ == "Quiver"), None)
        nx = len(self.r.x)
        step = max(1, round(max(nx, len(self.r.y)) / 25))
        sl = (slice(step // 2, None, step), slice(step // 2, None, step))

        def update(index: int):
            mesh.set_array(self.r.field("eta", index).ravel())
            if quiver is not None:
                quiver.set_UVC(self.r.field("u", index)[sl], self.r.field("v", index)[sl])
            ax.set_title(f"Sea surface elevation at t = {_fmt_time(self.r.time[index], self.tu)}")
            return (mesh,)

        anim = animation.FuncAnimation(fig, update, frames=len(self.r.time), blit=False)
        if path.suffix == ".mp4" and animation.writers.is_available("ffmpeg"):
            writer = animation.FFMpegWriter(fps=fps)
        else:
            path = path.with_suffix(".gif")
            writer = animation.PillowWriter(fps=fps)
        anim.save(path, writer=writer, dpi=100)
        plt.close(fig)
        return path


# ----------------------------------------------------------------------------- driver


def plot_results(
    path: str | Path,
    kinds: Sequence[str] = DEFAULT_KINDS,
    times: Sequence[float] | None = None,
    points: Sequence[tuple[float, float]] = (),
    hovmoller_y: float | None = None,
    out_dir: str | Path | None = None,
    fmt: str = "png",
    dpi: int = 150,
    show: bool = False,
    fps: float = 10.0,
) -> list[Path]:
    """Write the requested plots of a result file and return their paths.

    ``times`` are in seconds (nearest output record; default: the last one).
    Kinds that do not apply to the file (e.g. ``points`` without points) are skipped.
    ``fps`` is the frame rate of the animation (one frame per output record).
    """
    if not fps > 0:
        raise ValueError(f"fps must be > 0, got {fps}")
    mpl = _mpl()
    if not show:
        mpl.use("Agg")
    import matplotlib.pyplot as plt

    unknown = set(kinds) - set(ALL_KINDS)
    if unknown:
        raise ValueError(f"unknown plot kind(s): {', '.join(sorted(unknown))}")

    results = Results.open(path)
    try:
        out = Path(out_dir) if out_dir else results.path.parent
        out.mkdir(parents=True, exist_ok=True)
        stem = results.path.stem
        p = Plotter(results, points)
        indices = sorted({results.time_index(t) for t in times}) if times else [len(results.time) - 1]
        written: list[Path] = []

        def save(fig, name: str) -> None:
            target = out / f"{stem}_{name}.{fmt}"
            fig.savefig(target, dpi=dpi)
            written.append(target)
            if not show:
                plt.close(fig)

        def tag(index: int) -> str:
            return f"t{results.time[index]:09.0f}s" if results.time.max() >= 1 else f"i{index:04d}"

        for kind in kinds:
            if kind == "map":
                for i in indices:
                    save(p.map(i), f"eta_{tag(i)}")
            elif kind == "speed":
                if results.has("u") and results.has("v"):
                    for i in indices:
                        save(p.speed(i), f"speed_{tag(i)}")
            elif kind == "timeseries":
                save(p.timeseries(), "diagnostics")
            elif kind == "hovmoller":
                if len(results.time) > 1:
                    save(p.hovmoller(hovmoller_y), "hovmoller")
            elif kind == "points":
                if points:
                    save(p.probe_series(), "points")
            elif kind == "animation":
                written.append(p.animation(out / f"{stem}_eta.mp4", fps=fps))
        if show:
            plt.show()
        return written
    finally:
        results.close()


__all__ = ["ALL_KINDS", "DEFAULT_KINDS", "Plotter", "Results", "plot_results"]
