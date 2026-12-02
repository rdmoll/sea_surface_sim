"""Two-dimensional rotating shallow-water model on an Arakawa C-grid.

Equations (depth-averaged, total depth ``H = h + eta``)::

    d(eta)/dt + div(H u) = 0
    du/dt + N(u) - f v = -g d(eta)/dx + tau_x/(rho H) - (Cd|u|/H + r) u + nu lap(u)
    dv/dt + N(v) + f u = -g d(eta)/dy + tau_y/(rho H) - (Cd|u|/H + r) v + nu lap(v)

where ``N`` is momentum advection (dropped when ``nonlinear = false``), ``f``
the Coriolis parameter (f-plane or beta-plane), ``tau`` the wind stress,
``Cd`` the quadratic bottom-drag coefficient and ``r`` a linear drag rate.

Discretisation
--------------
* C-grid, all arrays of shape ``(ny, nx)``: ``eta[j, i]`` at cell centres,
  ``u[j, i]`` on the west face of cell ``(j, i)``, ``v[j, i]`` on its south face.
* Second-order centred differences; explicit Runge-Kutta time stepping (RK3/RK4).
* Boundaries: ``periodic`` or ``wall`` (no normal flow, free slip) per axis.
  Cells shallower than ``min_depth`` are land; faces touching land are closed,
  which gives coastlines and islands of any shape.
* Optional sponge layers along wall boundaries absorb outgoing waves,
  approximating an open boundary.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator, Sequence

import numpy as np

from seasim.config import Config
from seasim.domain import build_bathymetry, build_initial_elevation

log = logging.getLogger(__name__)

State = tuple[np.ndarray, np.ndarray, np.ndarray]  # (eta, u, v)


class SimulationError(RuntimeError):
    """Raised when the numerical solution becomes unphysical or unstable."""


class _Shifter:
    """Neighbour access along x (axis 1) and y (axis 0) honouring the boundary type.

    ``xp(a)[j, i] == a[j, i+1]`` and ``xm(a)[j, i] == a[j, i-1]`` (likewise ``yp``/``ym``).
    On a periodic axis values wrap around. On a wall axis the value beyond the
    domain is 0 (``edge=False``: use for velocities normal to that wall, which
    vanish there) or a copy of the boundary value (``edge=True``: zero gradient,
    used for scalars and tangential velocity, i.e. free slip).
    """

    def __init__(self, periodic_x: bool, periodic_y: bool):
        self.periodic = {1: periodic_x, 0: periodic_y}

    def _shift(self, a: np.ndarray, k: int, axis: int, edge: bool) -> np.ndarray:
        b = np.roll(a, -k, axis=axis)
        if not self.periodic[axis]:
            index: list[slice | int] = [slice(None)] * a.ndim
            index[axis] = -1 if k > 0 else 0
            sel = tuple(index)
            b[sel] = a[sel] if edge else 0
        return b

    def xp(self, a: np.ndarray, edge: bool = False) -> np.ndarray:
        return self._shift(a, 1, 1, edge)

    def xm(self, a: np.ndarray, edge: bool = False) -> np.ndarray:
        return self._shift(a, -1, 1, edge)

    def yp(self, a: np.ndarray, edge: bool = False) -> np.ndarray:
        return self._shift(a, 1, 0, edge)

    def ym(self, a: np.ndarray, edge: bool = False) -> np.ndarray:
        return self._shift(a, -1, 0, edge)


class ShallowWaterModel:
    name = "shallow_water"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        grid, sw, phys = cfg.grid, cfg.shallow_water, cfg.physics
        self.dx, self.dy = grid.dx, grid.dy
        self.g = phys.gravity
        self.rho = phys.rho_water
        self.s = _Shifter(sw.boundary_x == "periodic", sw.boundary_y == "periodic")
        s = self.s

        # Bathymetry and land/sea masks.
        self.depth = build_bathymetry(cfg)
        self.wet = self.depth >= sw.min_depth
        if not self.wet.any():
            raise SimulationError("every cell is land (still-water depth < shallow_water.min_depth)")
        wet_f = self.wet.astype(float)
        self.h = np.where(self.wet, self.depth, 0.0)
        self.wet_f = wet_f
        self.umask = wet_f * s.xm(wet_f)  # open faces: water on both sides
        self.vmask = wet_f * s.ym(wet_f)

        # Coriolis parameter at u points (cell-centre y) and v points (face y).
        y_c = (np.arange(grid.ny) + 0.5) * grid.dy
        y_f = np.arange(grid.ny) * grid.dy
        y_ref = grid.ly / 2
        self.f_u = (phys.f0 + phys.beta * (y_c - y_ref))[:, None]
        self.f_v = (phys.f0 + phys.beta * (y_f - y_ref))[:, None]

        # Wind stress (uniform in space).
        w = cfg.wind
        speed = math.hypot(w.u10, w.v10)
        self.tau_x = w.rho_air * w.drag_coefficient * speed * w.u10
        self.tau_y = w.rho_air * w.drag_coefficient * speed * w.v10
        self.has_wind = speed > 0

        # Sponge layer damping rate at centres / u faces / v faces.
        sigma = self._sponge()
        self.sponge_c = sigma
        self.sponge_u = 0.5 * (sigma + s.xm(sigma, edge=True))
        self.sponge_v = 0.5 * (sigma + s.ym(sigma, edge=True))
        self.has_sponge = bool(sigma.any())

        self.dt_max = self._stable_dt()
        if sw.dt is not None and sw.dt > self.dt_max:
            log.warning(
                "shallow_water.dt = %g s exceeds the estimated stability limit %.3g s", sw.dt, self.dt_max
            )

        # Initial state.
        eta0 = build_initial_elevation(cfg) * wet_f
        if np.any((self.h + eta0)[self.wet] <= 0):
            raise SimulationError("initial elevation makes the total water depth non-positive")
        self.state: State = (eta0, np.zeros_like(eta0), np.zeros_like(eta0))
        self.t = 0.0

    # ------------------------------------------------------------------ setup helpers

    def _sponge(self) -> np.ndarray:
        sw, grid = self.cfg.shallow_water, self.cfg.grid
        sigma = np.zeros((grid.ny, grid.nx))
        width = sw.sponge_width
        if width == 0 or sw.sponge_rate == 0:
            return sigma

        def profile(d: np.ndarray) -> np.ndarray:  # d = distance from the edge, in cells
            return sw.sponge_rate * np.clip((width - d) / width, 0.0, None) ** 2

        i = np.arange(grid.nx, dtype=float)[None, :]
        j = np.arange(grid.ny, dtype=float)[:, None]
        distance = {"west": i, "east": grid.nx - 1 - i, "south": j, "north": grid.ny - 1 - j}
        for side in sw.sponge_sides:
            sigma = np.maximum(sigma, profile(distance[side]))
        return sigma

    def _stable_dt(self) -> float:
        """Conservative explicit time-step limit from waves, viscosity and damping."""
        sw = self.cfg.shallow_water
        inv_d2 = 1 / self.dx**2 + 1 / self.dy**2
        c_max = math.sqrt(self.g * float(self.h.max()))
        limits = [sw.cfl / (c_max * math.sqrt(inv_d2))]
        if sw.viscosity > 0:
            limits.append(sw.cfl * 0.5 / (sw.viscosity * inv_d2))
        damping = sw.linear_drag + (sw.sponge_rate if self.has_sponge else 0.0)
        if damping > 0:
            limits.append(sw.cfl * 2.0 / damping)
        f_max = float(max(np.abs(self.f_u).max(), np.abs(self.f_v).max()))
        if f_max > 0:
            limits.append(sw.cfl / f_max)
        return min(limits)

    def time_step(self, interval: float) -> tuple[float, int]:
        """Time step and step count that divide ``interval`` exactly."""
        dt_target = self.cfg.shallow_water.dt or self.dt_max
        n = max(1, math.ceil(interval / dt_target - 1e-9))
        return interval / n, n

    # ------------------------------------------------------------------ physics

    def _wind_ramp(self, t: float) -> float:
        ramp = self.cfg.wind.ramp_time
        if ramp <= 0 or t >= ramp:
            return 1.0
        return 0.5 * (1.0 - math.cos(math.pi * t / ramp))

    def rhs(self, t: float, state: State) -> State:
        """Time tendencies (d eta/dt, du/dt, dv/dt)."""
        eta, u, v = state
        s, dx, dy, g = self.s, self.dx, self.dy, self.g
        sw = self.cfg.shallow_water

        H = self.h + eta  # total depth at centres (0 on land)
        H_u = 0.5 * (H + s.xm(H, edge=True))
        H_v = 0.5 * (H + s.ym(H, edge=True))

        # Continuity: flux-form, so total volume is conserved to round-off.
        if sw.nonlinear:
            flux_x, flux_y = H_u * u, H_v * v
        else:
            flux_x = 0.5 * (self.h + s.xm(self.h, edge=True)) * u
            flux_y = 0.5 * (self.h + s.ym(self.h, edge=True)) * v
        deta = -((s.xp(flux_x) - flux_x) / dx + (s.yp(flux_y) - flux_y) / dy)

        # Velocities interpolated to the other component's points.
        v_at_u = 0.25 * (v + s.yp(v) + s.xm(v, edge=True) + s.xm(s.yp(v), edge=True))
        u_at_v = 0.25 * (u + s.xp(u) + s.ym(u, edge=True) + s.ym(s.xp(u), edge=True))

        # Pressure gradient + Coriolis.
        du = -g * (eta - s.xm(eta, edge=True)) / dx + self.f_u * v_at_u
        dv = -g * (eta - s.ym(eta, edge=True)) / dy - self.f_v * u_at_v

        if sw.nonlinear:
            du -= u * (s.xp(u) - s.xm(u)) / (2 * dx) + v_at_u * (
                s.yp(u, edge=True) - s.ym(u, edge=True)
            ) / (2 * dy)
            dv -= u_at_v * (s.xp(v, edge=True) - s.xm(v, edge=True)) / (2 * dx) + v * (
                s.yp(v) - s.ym(v)
            ) / (2 * dy)

        if sw.viscosity > 0:
            lap_u = (s.xp(u) - 2 * u + s.xm(u)) / dx**2 + (
                s.yp(u, edge=True) - 2 * u + s.ym(u, edge=True)
            ) / dy**2
            lap_v = (s.xp(v, edge=True) - 2 * v + s.xm(v, edge=True)) / dx**2 + (
                s.yp(v) - 2 * v + s.ym(v)
            ) / dy**2
            du += sw.viscosity * lap_u
            dv += sw.viscosity * lap_v

        # Depth used in the stress terms; floored to avoid division by ~0 at closed faces.
        Hs_u = np.maximum(H_u if sw.nonlinear else 0.5 * (self.h + s.xm(self.h, edge=True)), sw.min_depth)
        Hs_v = np.maximum(H_v if sw.nonlinear else 0.5 * (self.h + s.ym(self.h, edge=True)), sw.min_depth)

        if sw.quadratic_drag > 0:
            du -= sw.quadratic_drag * np.sqrt(u**2 + v_at_u**2) / Hs_u * u
            dv -= sw.quadratic_drag * np.sqrt(u_at_v**2 + v**2) / Hs_v * v
        if sw.linear_drag > 0:
            du -= sw.linear_drag * u
            dv -= sw.linear_drag * v

        if self.has_wind:
            ramp = self._wind_ramp(t)
            du += ramp * self.tau_x / (self.rho * Hs_u)
            dv += ramp * self.tau_y / (self.rho * Hs_v)

        if self.has_sponge:
            deta -= self.sponge_c * eta
            du -= self.sponge_u * u
            dv -= self.sponge_v * v

        return deta * self.wet_f, du * self.umask, dv * self.vmask

    # ------------------------------------------------------------------ time stepping

    def step(self, dt: float) -> None:
        t, y = self.t, self.state

        def comb(*terms: tuple[float, State]) -> State:
            """Linear combination sum(c * state) of states."""
            out = tuple(terms[0][0] * a for a in terms[0][1])
            for c, k in terms[1:]:
                for o, a in zip(out, k):
                    o += c * a
            return out  # type: ignore[return-value]

        rhs = self.rhs
        if self.cfg.shallow_water.time_scheme == "rk4":
            k1 = rhs(t, y)
            k2 = rhs(t + dt / 2, comb((1, y), (dt / 2, k1)))
            k3 = rhs(t + dt / 2, comb((1, y), (dt / 2, k2)))
            k4 = rhs(t + dt, comb((1, y), (dt, k3)))
            self.state = comb((1, y), (dt / 6, k1), (dt / 3, k2), (dt / 3, k3), (dt / 6, k4))
        else:  # strong-stability-preserving RK3 (Shu & Osher 1988)
            y1 = comb((1, y), (dt, rhs(t, y)))
            y2 = comb((3 / 4, y), (1 / 4, y1), (dt / 4, rhs(t + dt, y1)))
            self.state = comb((1 / 3, y), (2 / 3, y2), (2 * dt / 3, rhs(t + dt / 2, y2)))
        self.t = t + dt

    def _check(self) -> None:
        eta = self.state[0]
        if not all(np.all(np.isfinite(a)) for a in self.state):
            raise SimulationError(
                f"solution became NaN/infinite at t = {self.t:.6g} s; "
                "reduce shallow_water.cfl or dt, or add viscosity/drag"
            )
        if np.any((self.h + eta)[self.wet] <= 0):
            raise SimulationError(
                f"total water depth became non-positive at t = {self.t:.6g} s "
                "(drying is not supported); increase shallow_water.min_depth or the depth"
            )

    # ------------------------------------------------------------------ output

    def static_fields(self) -> dict[str, np.ndarray]:
        return {"depth": self.depth, "land_mask": (~self.wet).astype(np.int8)}

    def _output_fields(self) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        eta, u, v = self.state
        s = self.s
        uc = 0.5 * (u + s.xp(u))  # velocities at cell centres
        vc = 0.5 * (v + s.yp(v))
        land = ~self.wet
        fields = {name: np.ma.masked_where(land, a) for name, a in (("eta", eta), ("u", uc), ("v", vc))}

        area = self.dx * self.dy
        H = self.h + eta
        potential = 0.5 * self.rho * self.g * float(np.sum(eta**2 * self.wet_f)) * area
        kinetic = 0.5 * self.rho * float(np.sum(H * (uc**2 + vc**2) * self.wet_f)) * area
        scalars = {
            "volume_anomaly": float(np.sum(eta * self.wet_f)) * area,
            "energy": potential + kinetic,
            "eta_max": float(eta[self.wet].max()),
            "eta_min": float(eta[self.wet].min()),
            "speed_max": float(np.sqrt(uc**2 + vc**2)[self.wet].max()),
        }
        return fields, scalars

    def run(self, times: Sequence[float]) -> Iterator[tuple[float, dict, dict]]:
        """Advance the model, yielding ``(t, fields, scalars)`` at each requested time."""
        for target in times:
            interval = target - self.t
            if interval > 0:
                dt, n = self.time_step(interval)
                # Overflow in a diverging run is caught by _check; don't flood the log first.
                with np.errstate(over="ignore", invalid="ignore"):
                    for _ in range(n):
                        self.step(dt)
                        self._check()
                self.t = target  # remove round-off drift
            fields, scalars = self._output_fields()
            yield self.t, fields, scalars

    def describe(self) -> list[str]:
        sw, phys = self.cfg.shallow_water, self.cfg.physics
        dt, n = self.time_step(self.cfg.output.interval)
        wet_fraction = self.wet.mean()
        return [
            f"bathymetry depth range: {self.depth.min():.4g} .. {self.depth.max():.4g} m "
            f"({100 * wet_fraction:.1f}% wet cells)",
            f"max gravity-wave speed: {math.sqrt(self.g * self.h.max()):.4g} m/s",
            f"Coriolis f0 = {phys.f0:.4g} 1/s, beta = {phys.beta:.4g} 1/(m s)",
            f"wind stress: ({self.tau_x:.4g}, {self.tau_y:.4g}) N/m^2",
            f"time scheme: {sw.time_scheme}, dt = {dt:.4g} s (stability estimate {self.dt_max:.4g} s), "
            f"{n} steps per output, {n * self.cfg.n_outputs} steps in total",
        ]
