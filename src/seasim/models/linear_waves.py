"""Phase-resolved linear (Airy) wind-wave field from a directional spectrum.

The sea surface is a superposition of free linear waves on a doubly periodic
domain of uniform (or infinite) depth::

    eta(x, t) = Re sum_k  c_k exp(i (k.x - omega_k t)),   omega^2 = g k tanh(k h)

Amplitudes follow ``|c_k| = sqrt(2 S(k) dkx dky)`` where ``S`` is a JONSWAP
frequency spectrum combined with cos^(2s) directional spreading and mapped to
wavenumber space through the exact dispersion relation (or a single regular
wave). Phases are uniformly random. Each output time is evaluated exactly with
one inverse FFT per field, so there is no time-stepping error.

Output fields are surface elevation and the linear-theory surface orbital
velocities u, v (horizontal) and w (vertical).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

from seasim.config import Config
from seasim.spectrum import cos2s_spreading, jonswap, linear_sea  # noqa: F401  (re-exported)


class LinearWavesModel:
    name = "linear_waves"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.sea = sea = linear_sea(cfg.grid, cfg.linear_waves, cfg.physics.gravity)
        k_safe = np.where(sea.k > 0, sea.k, 1.0)
        orbital = np.where(sea.k > 0, sea.omega / sea.tanh_kh / k_safe, 0.0) * sea.c  # omega coth(kh) c / k
        self._coef = {
            "eta": sea.c,
            "u": orbital * sea.kx,
            "v": orbital * sea.ky,
            "w": -1j * sea.omega * sea.c,
        }
        self.hs_resolved = sea.hs_resolved
        self.wavelength_peak = sea.peak_wavelength

    def fields_at(self, t: float) -> dict[str, np.ndarray]:
        return {name: self.sea.field(coef, t) for name, coef in self._coef.items()}

    def static_fields(self) -> dict[str, np.ndarray]:
        return {}

    def run(self, times: Sequence[float]) -> Iterator[tuple[float, dict, dict]]:
        for t in times:
            fields = self.fields_at(t)
            eta = fields["eta"]
            scalars = {
                "eta_max": float(eta.max()),
                "eta_min": float(eta.min()),
                "hs_estimate": 4 * float(eta.std()),
            }
            yield t, fields, scalars

    def describe(self) -> list[str]:
        return describe_sea_state(self.cfg, self.cfg.linear_waves, self.sea)


def describe_sea_state(cfg: Config, w, sea) -> list[str]:
    depth = "infinite (deep water)" if w.depth is None else f"{w.depth:g} m"
    if w.spectrum == "regular":
        kx, ky = sea.regular_k
        k = float(np.hypot(kx, ky))
        lines = [
            f"regular wave: amplitude = {w.amplitude} m, wavelength {2 * np.pi / k:.4g} m, "
            f"steepness ka = {k * w.amplitude:.3g}, direction {np.degrees(np.arctan2(ky, kx)):.1f} deg",
        ]
    else:
        lines = [
            f"JONSWAP: Hs = {w.hs} m, Tp = {w.tp} s, gamma = {w.gamma}, "
            f"direction = {w.direction} deg, spreading s = {w.spreading}",
            f"Hs resolved by the grid: {sea.hs_resolved:.4g} m",
        ]
    lines.append(f"depth: {depth}")
    lines.append(
        f"peak wavelength: {sea.peak_wavelength:.4g} m "
        f"({sea.peak_wavelength / max(cfg.grid.dx, cfg.grid.dy):.1f} grid cells)"
    )
    return lines
