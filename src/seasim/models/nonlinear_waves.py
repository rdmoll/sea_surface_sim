"""Nonlinear phase-resolved surface waves with the High-Order Spectral (HOS) method.

The flow is potential (inviscid, irrotational). It is described by the
surface elevation ``eta(x, t)`` and the velocity potential on the surface,
``phi_s(x, t) = phi(x, eta, t)``, which obey (Zakharov 1968)::

    d(eta)/dt   = -grad(eta).grad(phi_s) + (1 + |grad eta|^2) W
    d(phi_s)/dt = -g eta - |grad phi_s|^2 / 2 + (1 + |grad eta|^2) W^2 / 2

where ``W = dphi/dz`` at the surface. ``W`` is found with the HOS expansion
(West et al. 1987; Dommermuth & Yue 1987): the potential is split into orders
``phi = phi(1) + ... + phi(M)``, each expanded in a Taylor series about z = 0,
which turns the surface boundary condition into a sequence of FFT operations.
Following West et al., every product is truncated consistently at order M, so
``order = 1`` is exactly linear theory and ``order = 3`` captures four-wave
(quartet) interactions: modulational (Benjamin-Feir) instability, nonlinear
frequency shifts and the steep crests of extreme waves.

Depth: ``depth`` omitted means infinitely deep water (vertical derivatives
``d^n/dz^n -> |k|^n``); a finite depth uses ``k^n`` (n even) and
``k^n tanh(kh)`` (n odd).

Numerics
--------
* Pseudo-spectral on a doubly periodic grid, real FFTs.
* Products are de-aliased by keeping only wavenumbers below
  ``dealias_fraction`` of the Nyquist wavenumber (default ``2/(M+1)``).
* Fourth-order Runge-Kutta with an integrating factor: the linear part of the
  equations is integrated exactly, so the time step is limited only by the
  (much slower) nonlinear terms.
* The run starts from a linear sea state (or, for a regular wave in deep water,
  the third-order Stokes solution). ``ramp_time`` switches the nonlinear terms
  on gradually, which suppresses the spurious transients of a linear start
  (Dommermuth 2000).

The model cannot represent breaking. If waves become too steep the solution
blows up, and the run stops with an error.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator, Sequence

import numpy as np

from seasim.config import Config
from seasim.models.linear_waves import describe_sea_state
from seasim.models.shallow_water import SimulationError
from seasim.spectrum import linear_sea

log = logging.getLogger(__name__)

Spectral = tuple[np.ndarray, np.ndarray]  # rfft2 coefficients of (eta, phi_s)


class NonlinearWavesModel:
    name = "nonlinear_waves"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        w = self.w = cfg.nonlinear_waves
        grid = cfg.grid
        self.g = g = cfg.physics.gravity
        self.order = w.order
        self.shape = (grid.ny, grid.nx)

        # Wavenumbers in np.fft.rfft2 layout: shape (ny, nx//2 + 1).
        kx = 2 * np.pi * np.fft.rfftfreq(grid.nx, grid.dx)
        ky = 2 * np.pi * np.fft.fftfreq(grid.ny, grid.dy)
        KX, KY = np.meshgrid(kx, ky)
        k = np.hypot(KX, KY)
        th = np.ones_like(k) if w.depth is None else np.tanh(k * w.depth)

        # First derivatives: the Nyquist modes have no well-defined derivative of a real field.
        nyq_x = grid.nx % 2 == 0 and np.isclose(np.abs(KX), np.pi / grid.dx)
        nyq_y = grid.ny % 2 == 0 and np.isclose(np.abs(KY), np.pi / grid.dy)
        self.ikx = np.where(nyq_x, 0.0, 1j * KX)
        self.iky = np.where(nyq_y, 0.0, 1j * KY)

        # d^n/dz^n of exp(kz) (deep) or cosh(k(z+h))/cosh(kh) (finite depth) at z = 0.
        self.dz = [np.ones_like(k)]
        for n in range(1, self.order + 1):
            self.dz.append(k**n * (th if n % 2 else 1.0))

        # De-aliasing filter.
        frac = w.kept_fraction
        self.keep = (np.abs(KX) <= frac * np.pi / grid.dx + 1e-12) & (np.abs(KY) <= frac * np.pi / grid.dy + 1e-12)

        # Exact propagator of the linear system  eta_t = K1 phi,  phi_t = -g eta.
        self.K1 = self.dz[1]
        self.omega = np.sqrt(g * self.K1)

        # Initial state.
        kx_full = 2 * np.pi * np.fft.fftfreq(grid.nx, grid.dx)
        ky_full = 2 * np.pi * np.fft.fftfreq(grid.ny, grid.dy)
        KXf, KYf = np.meshgrid(kx_full, ky_full)
        keep_full = (np.abs(KXf) <= frac * np.pi / grid.dx + 1e-12) & (
            np.abs(KYf) <= frac * np.pi / grid.dy + 1e-12
        )
        try:
            self.sea = sea = linear_sea(grid, w, g, keep=keep_full)
        except ValueError as exc:
            raise SimulationError(str(exc)) from exc
        if w.spectrum == "regular" and w.depth is None and self.order > 1:
            eta0, phi0 = self._stokes_initial()
        else:
            eta0, phi0 = sea.field(sea.c, 0.0), sea.field(sea.phi_coef, 0.0)
        self.state: Spectral = (self._filter(np.fft.rfft2(eta0)), self._filter(np.fft.rfft2(phi0)))
        self.t = 0.0
        self.energy0 = self._energy(self.state)

        self.dt_target = w.dt if w.dt is not None else w.tp / 32
        if self.dt_target > w.tp / 8:
            log.warning("nonlinear_waves.dt = %g s is large compared with the wave period", self.dt_target)

    # ------------------------------------------------------------------ setup helpers

    def _filter(self, a: np.ndarray) -> np.ndarray:
        return np.where(self.keep, a, 0.0)

    def _stokes_initial(self) -> tuple[np.ndarray, np.ndarray]:
        """Third-order deep-water Stokes wave (amplitude a of the first harmonic)."""
        grid, a = self.cfg.grid, self.w.amplitude
        kx, ky = self.sea.regular_k
        k = math.hypot(kx, ky)
        x = np.arange(grid.nx) * grid.dx
        y = np.arange(grid.ny) * grid.dy
        X, Y = np.meshgrid(x, y)
        theta = kx * X + ky * Y
        eps = k * a
        if eps > 0.35:
            log.warning("regular wave steepness ka = %.3g is close to breaking; HOS may become unstable", eps)
        eta = a * (np.cos(theta) + 0.5 * eps * np.cos(2 * theta) + 3 / 8 * eps**2 * np.cos(3 * theta))
        omega = math.sqrt(self.g * k) * (1 + 0.5 * eps**2)
        phi_s = omega / k * a * np.exp(k * eta) * np.sin(theta)
        return eta, phi_s

    def _propagate(self, u: Spectral, h: float) -> Spectral:
        """Apply the exact linear propagator over time h."""
        eta, phi = u
        wh = self.omega * h
        c, s = np.cos(wh), np.sin(wh)
        with np.errstate(invalid="ignore", divide="ignore"):
            k_over_w = np.where(self.omega > 0, self.K1 / self.omega, 0.0)
            g_over_w = np.where(self.omega > 0, self.g / self.omega, 0.0)
        g_sin = np.where(self.omega > 0, g_over_w * s, self.g * h)
        return (c * eta + k_over_w * s * phi, -g_sin * eta + c * phi)

    # ------------------------------------------------------------------ physics

    def _ramp(self, t: float) -> float:
        ta = self.w.ramp_time
        if ta <= 0:
            return 1.0
        return 1.0 - math.exp(-((t / ta) ** 4))

    def _irfft(self, a: np.ndarray) -> np.ndarray:
        return np.fft.irfft2(a, s=self.shape)

    def _vertical_velocity(self, eta: np.ndarray, phi_hat: np.ndarray) -> list[np.ndarray]:
        """Order-by-order surface vertical velocity W(m), m = 1..M (index 0 unused)."""
        M = self.order
        eta_pow = [np.ones_like(eta)]  # eta^n / n!
        for n in range(1, M):
            eta_pow.append(eta_pow[-1] * eta / n)
        phi = [None, phi_hat]  # spectral potential at z = 0, by order
        for m in range(2, M + 1):
            acc = np.zeros_like(eta)
            for n in range(1, m):
                acc -= eta_pow[n] * self._irfft(self.dz[n] * phi[m - n])
            phi.append(self._filter(np.fft.rfft2(acc)))
        W: list[np.ndarray] = [np.zeros_like(eta)]
        for m in range(1, M + 1):
            acc = np.zeros_like(eta)
            for n in range(m):
                acc += eta_pow[n] * self._irfft(self.dz[n + 1] * phi[m - n])
            W.append(acc)
        return W

    def _surface_terms(self, u: Spectral):
        """Physical-space eta, gradients and W orders for a spectral state."""
        eta_hat, phi_hat = u
        eta = self._irfft(eta_hat)
        grads = [self._irfft(op * f) for f in (eta_hat, phi_hat) for op in (self.ikx, self.iky)]
        return eta, grads, self._vertical_velocity(eta, phi_hat)

    def _tendencies(self, u: Spectral, nonlinear_only: bool) -> tuple[np.ndarray, np.ndarray]:
        """Physical-space (eta_t, phi_t), consistently truncated at order M."""
        M = self.order
        eta, (ex, ey, px, py), W = self._surface_terms(u)
        grad_eta2 = ex**2 + ey**2

        def w_sum(max_order: int) -> np.ndarray:
            return sum((W[m] for m in range(1, max_order + 1)), np.zeros_like(eta))

        def ww_sum(max_order: int) -> np.ndarray:  # sum of W(i) W(j) with i + j <= max_order
            acc = np.zeros_like(eta)
            for i in range(1, max_order):
                for j in range(1, max_order - i + 1):
                    acc += W[i] * W[j]
            return acc

        eta_t = w_sum(M) - (W[1] if nonlinear_only else 0.0)
        phi_t = np.zeros_like(eta) if nonlinear_only else -self.g * eta
        if M >= 2:
            eta_t += -(ex * px + ey * py)
            phi_t += -0.5 * (px**2 + py**2) + 0.5 * ww_sum(M)
        if M >= 3:
            eta_t += grad_eta2 * w_sum(M - 2)
        if M >= 4:
            phi_t += 0.5 * grad_eta2 * ww_sum(M - 2)
        return eta_t, phi_t

    def _nonlinear(self, t: float, u: Spectral) -> Spectral:
        if self.order == 1:
            return (np.zeros_like(u[0]), np.zeros_like(u[1]))
        eta_t, phi_t = self._tendencies(u, nonlinear_only=True)
        r = self._ramp(t)
        return (self._filter(r * np.fft.rfft2(eta_t)), self._filter(r * np.fft.rfft2(phi_t)))

    def _energy(self, u: Spectral) -> float:
        """Mean energy per unit area, rho * (g <eta^2> + <phi_s eta_t>) / 2 (J/m^2)."""
        eta = self._irfft(u[0])
        phi = self._irfft(u[1])
        eta_t, _ = self._tendencies(u, nonlinear_only=False)
        return 0.5 * self.cfg.physics.rho_water * float(np.mean(self.g * eta**2 + phi * eta_t))

    # ------------------------------------------------------------------ time stepping

    def step(self, h: float) -> None:
        """Integrating-factor RK4 (Lawson) step: exact for the linear part."""
        t, u = self.t, self.state
        P = self._propagate
        N = self._nonlinear

        def axpy(a: Spectral, coef: float, b: Spectral) -> Spectral:
            return (a[0] + coef * b[0], a[1] + coef * b[1])

        k1 = N(t, u)
        k2 = N(t + h / 2, P(axpy(u, h / 2, k1), h / 2))
        k3 = N(t + h / 2, axpy(P(u, h / 2), h / 2, k2))
        k4 = N(t + h, axpy(P(u, h), h, P(k3, h / 2)))
        k23 = P(axpy(k2, 1.0, k3), h / 2)
        new = P(u, h)
        new = axpy(new, h / 6, P(k1, h))
        new = axpy(new, h / 3, k23)
        new = axpy(new, h / 6, k4)
        self.state = new
        self.t = t + h

    def _check(self) -> None:
        if not all(np.all(np.isfinite(a)) for a in self.state):
            raise SimulationError(
                f"the solution blew up at t = {self.t:.6g} s, most likely because waves became steep enough "
                "to break (which HOS cannot represent); lower hs/amplitude or order, or increase ramp_time"
            )

    # ------------------------------------------------------------------ output

    def static_fields(self) -> dict[str, np.ndarray]:
        return {}

    def fields(self) -> dict[str, np.ndarray]:
        eta, (ex, ey, px, py), W = self._surface_terms(self.state)
        w = sum(W[1:], np.zeros_like(eta))
        # Surface velocity from the chain rule, grad(phi_s) = grad(phi) + W grad(eta),
        # truncated at order M like the evolution equations (order 1 gives linear theory).
        w_low = sum(W[1 : self.order], np.zeros_like(eta))
        return {"eta": eta, "u": px - w_low * ex, "v": py - w_low * ey, "w": w}

    def run(self, times: Sequence[float]) -> Iterator[tuple[float, dict, dict]]:
        for target in times:
            interval = target - self.t
            if interval > 1e-12:
                n = max(1, math.ceil(interval / self.dt_target - 1e-9))
                with np.errstate(over="ignore", invalid="ignore"):
                    for _ in range(n):
                        self.step(interval / n)
                        self._check()
                self.t = target
            fields = self.fields()
            eta = fields["eta"]
            scalars = {
                "eta_max": float(eta.max()),
                "eta_min": float(eta.min()),
                "hs_estimate": 4 * float(eta.std()),
                "energy_density": self._energy(self.state),
            }
            yield self.t, fields, scalars

    def describe(self) -> list[str]:
        w, grid = self.w, self.cfg.grid
        n = max(1, math.ceil(self.cfg.output.interval / self.dt_target - 1e-9))
        k_cut = w.kept_fraction * math.pi / max(grid.dx, grid.dy)
        return [
            *describe_sea_state(self.cfg, w, self.sea),
            f"HOS order M = {self.order}, de-aliasing keeps |k| < {k_cut:.4g} rad/m "
            f"(wavelengths > {2 * math.pi / k_cut:.3g} m)",
            f"time step: {self.cfg.output.interval / n:.4g} s ({n} per output, "
            f"{n * self.cfg.n_outputs} in total), nonlinear ramp time {w.ramp_time:g} s",
        ]
