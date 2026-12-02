"""Phase-resolved linear (Airy) wind-wave field from a directional spectrum.

The sea surface is a superposition of free linear waves on a doubly periodic
domain of uniform depth::

    eta(x, t) = Re sum_k  c_k exp(i (k.x - omega_k t)),   omega^2 = g k tanh(k h)

Amplitudes follow ``|c_k| = sqrt(2 S(k) dkx dky)`` where ``S`` is a JONSWAP
frequency spectrum combined with cos^(2s) directional spreading and mapped to
wavenumber space through the exact finite-depth dispersion relation. Phases
are uniformly random. Each output time is evaluated exactly with one inverse
FFT per field, so there is no time-stepping error.

Output fields are surface elevation and the linear-theory surface orbital
velocities u, v (horizontal) and w (vertical).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator, Sequence

import numpy as np

from seasim.config import Config

log = logging.getLogger(__name__)


def jonswap_shape(f: np.ndarray, fp: float, gamma: float) -> np.ndarray:
    """Un-normalised JONSWAP frequency spectrum shape (f^-5 tail with peak enhancement)."""
    f = np.asarray(f, dtype=float)
    out = np.zeros_like(f)
    pos = f > 0
    fpos = f[pos]
    sigma = np.where(fpos <= fp, 0.07, 0.09)
    r = np.exp(-((fpos - fp) ** 2) / (2 * sigma**2 * fp**2))
    out[pos] = fpos**-5 * np.exp(-1.25 * (fp / fpos) ** 4) * gamma**r
    return out


def jonswap(f: np.ndarray, hs: float, tp: float, gamma: float) -> np.ndarray:
    """JONSWAP spectrum S(f) in m^2/Hz, scaled so that 4*sqrt(m0) = hs."""
    fp = 1.0 / tp
    f_fine = np.linspace(0.0, 20 * fp, 200_001)
    m0_shape = float(np.sum(jonswap_shape(f_fine, fp, gamma))) * (f_fine[1] - f_fine[0])
    return (hs / 4) ** 2 / m0_shape * jonswap_shape(f, fp, gamma)


def cos2s_spreading(theta: np.ndarray, theta0: float, s: float) -> np.ndarray:
    """Directional distribution D(theta) = C(s) cos^(2s)((theta - theta0)/2), integrating to 1."""
    dtheta = np.angle(np.exp(1j * (theta - theta0)))  # wrapped to (-pi, pi]
    log_c = math.lgamma(s + 1) - math.lgamma(s + 0.5) - math.log(2 * math.sqrt(math.pi))
    return math.exp(log_c) * np.cos(dtheta / 2) ** (2 * s)


class LinearWavesModel:
    name = "linear_waves"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        lw, grid, g = cfg.linear_waves, cfg.grid, cfg.physics.gravity
        nx, ny, dx, dy = grid.nx, grid.ny, grid.dx, grid.dy

        kx = 2 * np.pi * np.fft.fftfreq(nx, dx)
        ky = 2 * np.pi * np.fft.fftfreq(ny, dy)
        KX, KY = np.meshgrid(kx, ky)
        k = np.hypot(KX, KY)
        kpos = k > 0
        k_safe = np.where(kpos, k, 1.0)

        kh = k_safe * lw.depth
        tanh_kh = np.tanh(kh)
        omega = np.sqrt(g * k_safe * tanh_kh)
        # Group velocity; 2kh/sinh(2kh) -> 0 in deep water (guard against overflow).
        ratio = np.where(kh < 20, 2 * kh / np.sinh(np.minimum(2 * kh, 40)), 0.0)
        cg = 0.5 * omega / k_safe * (1 + ratio)

        # Spectral density in (kx, ky): S(kx,ky) = S_f(f) (df/dk) D(theta) / k.
        f = omega / (2 * np.pi)
        theta = np.arctan2(KY, KX)
        s_k = (
            jonswap(f, lw.hs, lw.tp, lw.gamma)
            * (cg / (2 * np.pi))
            * cos2s_spreading(theta, math.radians(lw.direction), lw.spreading)
            / k_safe
        )
        s_k[~kpos] = 0.0
        dk = (2 * np.pi / grid.lx) * (2 * np.pi / grid.ly)
        amplitude = np.sqrt(2 * s_k * dk)

        rng = np.random.default_rng(lw.seed)
        phase = rng.uniform(0.0, 2 * np.pi, size=amplitude.shape)
        n = nx * ny  # np.fft.ifft2 divides by n; undo that to get a plain sum
        c = n * amplitude * np.exp(1j * phase)

        # Linear-theory surface orbital velocities.
        coth_kh = 1.0 / tanh_kh
        self._coef = {
            "eta": c,
            "u": c * omega * coth_kh * KX / k_safe,
            "v": c * omega * coth_kh * KY / k_safe,
            "w": -1j * omega * c,
        }
        self._omega = np.where(kpos, omega, 0.0)

        self.hs_resolved = 4 * math.sqrt(0.5 * float(np.sum(amplitude**2)))
        self.wavelength_peak = self._peak_wavelength()
        if self.hs_resolved < 0.95 * lw.hs:
            log.warning(
                "the grid resolves only Hs = %.3g m of the requested %.3g m: the peak wavelength is "
                "%.4g m, the grid spacing should be well below it and the domain several times larger",
                self.hs_resolved,
                lw.hs,
                self.wavelength_peak,
            )

    def _peak_wavelength(self) -> float:
        lw, g = self.cfg.linear_waves, self.cfg.physics.gravity
        omega_p = 2 * np.pi / lw.tp
        k = omega_p**2 / g  # deep-water guess, refined by Newton iteration
        for _ in range(50):
            fk = g * k * math.tanh(k * lw.depth) - omega_p**2
            dfk = g * math.tanh(k * lw.depth) + g * k * lw.depth / math.cosh(min(k * lw.depth, 300)) ** 2
            k -= fk / dfk
        return 2 * np.pi / k

    def fields_at(self, t: float) -> dict[str, np.ndarray]:
        rot = np.exp(-1j * self._omega * t)
        return {name: np.fft.ifft2(coef * rot).real for name, coef in self._coef.items()}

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
        lw = self.cfg.linear_waves
        return [
            f"JONSWAP: Hs = {lw.hs} m, Tp = {lw.tp} s, gamma = {lw.gamma}, "
            f"direction = {lw.direction} deg, spreading s = {lw.spreading}",
            f"peak wavelength: {self.wavelength_peak:.4g} m "
            f"({self.wavelength_peak / max(self.cfg.grid.dx, self.cfg.grid.dy):.1f} grid cells)",
            f"Hs resolved by the grid: {self.hs_resolved:.4g} m",
        ]
