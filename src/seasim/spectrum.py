"""Wave spectra, dispersion and random linear sea states shared by the wave models.

A sea state is a set of complex amplitudes ``c`` laid out like ``np.fft.fft2``
output: ``c[j, i]`` belongs to the free wave with wavenumber ``(kx[i], ky[j])``
travelling along that vector, so that the linear surface is::

    eta(x, t) = Re sum_k c_k exp(i (k.x - omega_k t)) = Re(ifft2(c * exp(-i omega t))) * nx * ny
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

from seasim.config import GridConfig, SeaStateConfig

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


def tanh_kh(k: np.ndarray | float, depth: float | None) -> np.ndarray:
    """tanh(k h); exactly 1 for infinitely deep water (depth None)."""
    if depth is None:
        return np.ones_like(np.asarray(k, dtype=float))
    return np.tanh(np.asarray(k, dtype=float) * depth)


def wavenumber_from_period(period: float, g: float, depth: float | None) -> float:
    """Solve omega^2 = g k tanh(k h) for k."""
    omega = 2 * math.pi / period
    k = omega**2 / g  # deep-water value
    if depth is None:
        return k
    for _ in range(100):  # Newton iteration
        th = math.tanh(k * depth)
        f = g * k * th - omega**2
        df = g * th + g * k * depth * (1 - th**2)
        step = f / df
        k -= step
        if abs(step) < 1e-14 * k:
            break
    return k


@dataclass
class LinearSea:
    """Free linear waves on a periodic grid (see module docstring for the layout of ``c``)."""

    kx: np.ndarray  # (ny, nx) wavenumber components, np.fft.fft2 layout
    ky: np.ndarray
    k: np.ndarray
    omega: np.ndarray  # angular frequency, 0 for the k = 0 mode
    tanh_kh: np.ndarray
    c: np.ndarray  # complex amplitudes, already multiplied by nx * ny
    hs_resolved: float  # 4 * sqrt(m0) of the amplitudes actually present
    peak_wavelength: float
    g: float
    regular_k: tuple[float, float] | None = None  # wavenumber vector of a regular wave

    def field(self, coef: np.ndarray, t: float) -> np.ndarray:
        """Real field Re(sum coef_k exp(i(k.x - omega t))) on the grid."""
        return np.fft.ifft2(coef * np.exp(-1j * self.omega * t)).real

    @property
    def phi_coef(self) -> np.ndarray:
        """Coefficients of the linear surface velocity potential: -i g / omega * c."""
        omega = np.where(self.omega > 0, self.omega, 1.0)
        return np.where(self.omega > 0, -1j * self.g / omega, 0.0) * self.c


def linear_sea(
    grid: GridConfig, waves: SeaStateConfig, g: float, keep: np.ndarray | None = None
) -> LinearSea:
    """Build the linear sea state described by ``waves`` on ``grid``.

    ``keep`` optionally masks (fft2 layout) the wavenumbers that may carry energy.
    """
    nx, ny, dx, dy = grid.nx, grid.ny, grid.dx, grid.dy
    kx1 = 2 * np.pi * np.fft.fftfreq(nx, dx)
    ky1 = 2 * np.pi * np.fft.fftfreq(ny, dy)
    KX, KY = np.meshgrid(kx1, ky1)
    k = np.hypot(KX, KY)
    kpos = k > 0
    k_safe = np.where(kpos, k, 1.0)
    th = tanh_kh(k_safe, waves.depth)
    omega = np.where(kpos, np.sqrt(g * k_safe * th), 0.0)
    n = nx * ny  # np.fft.ifft2 divides by n; undo that to get a plain sum
    k_peak = wavenumber_from_period(waves.tp, g, waves.depth)
    regular_k = None

    if waves.spectrum == "regular":
        theta = math.radians(waves.direction)
        m = round(k_peak * math.cos(theta) * grid.lx / (2 * np.pi))
        p = round(k_peak * math.sin(theta) * grid.ly / (2 * np.pi))
        if m == 0 and p == 0:
            raise ValueError("the domain is smaller than one wavelength of the regular wave")
        amplitude = np.zeros((ny, nx))
        amplitude[p % ny, m % nx] = waves.amplitude
        kvec = (2 * np.pi * m / grid.lx, 2 * np.pi * p / grid.ly)
        k_actual = math.hypot(*kvec)
        if abs(k_actual - k_peak) > 0.01 * k_peak or abs(math.atan2(kvec[1], kvec[0]) - theta) > 0.01:
            th_a = 1.0 if waves.depth is None else math.tanh(k_actual * waves.depth)
            period = 2 * np.pi / math.sqrt(g * k_actual * th_a)
            log.warning(
                "the regular wave was snapped to the nearest wavenumber that fits the periodic domain: "
                "wavelength %.4g m (requested %.4g m), direction %.1f deg, linear period %.4g s",
                2 * np.pi / k_actual, 2 * np.pi / k_peak, math.degrees(math.atan2(kvec[1], kvec[0])), period,
            )
        regular_k = kvec
        phase = np.zeros((ny, nx))
    else:
        # Spectral density in (kx, ky): S(kx,ky) = S_f(f) (df/dk) D(theta) / k.
        kh = k_safe * (waves.depth if waves.depth is not None else np.inf)
        with np.errstate(over="ignore", invalid="ignore"):
            ratio = np.where(kh < 20, 2 * kh / np.sinh(np.minimum(2 * kh, 40)), 0.0)
        cg = 0.5 * omega / k_safe * (1 + ratio)
        s_k = (
            jonswap(omega / (2 * np.pi), waves.hs, waves.tp, waves.gamma)
            * (cg / (2 * np.pi))
            * cos2s_spreading(np.arctan2(KY, KX), math.radians(waves.direction), waves.spreading)
            / k_safe
        )
        s_k[~kpos] = 0.0
        dk = (2 * np.pi / grid.lx) * (2 * np.pi / grid.ly)
        amplitude = np.sqrt(2 * s_k * dk)
        phase = np.random.default_rng(waves.seed).uniform(0.0, 2 * np.pi, size=amplitude.shape)

    if keep is not None:
        amplitude = np.where(keep, amplitude, 0.0)
    sea = LinearSea(
        kx=KX, ky=KY, k=k, omega=omega, tanh_kh=th, c=n * amplitude * np.exp(1j * phase),
        hs_resolved=4 * math.sqrt(0.5 * float(np.sum(amplitude**2))),
        peak_wavelength=2 * np.pi / k_peak, g=g, regular_k=regular_k,
    )
    if waves.spectrum == "jonswap" and sea.hs_resolved < 0.95 * waves.hs:
        log.warning(
            "the grid resolves only Hs = %.3g m of the requested %.3g m: the peak wavelength is "
            "%.4g m, the grid spacing should be well below it and the domain several times larger",
            sea.hs_resolved, waves.hs, sea.peak_wavelength,
        )
    return sea
