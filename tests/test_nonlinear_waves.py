import math

import numpy as np
import pytest

from seasim.config import ConfigError
from seasim.models import LinearWavesModel, NonlinearWavesModel, SimulationError

G = 9.81


def _waves_config(make_config, section, body, **grid):
    grid = {"nx": 64, "ny": 64, "dx": 4.0, "dy": 4.0, **grid}
    return make_config(f"[{section}]\n{body}", model=section, **grid)


@pytest.mark.parametrize("depth", [None, 20.0])
def test_order_one_is_linear_theory(make_config, depth):
    """With M = 1 and the linear part integrated exactly, HOS must reproduce the linear model."""
    body = "hs = 1.0\ntp = 5.0\nseed = 3\n" + (f"depth = {depth}\n" if depth else "")
    hos = NonlinearWavesModel(_waves_config(make_config, "nonlinear_waves", body + "order = 1\ndealias_fraction = 1.0"))
    lin = LinearWavesModel(_waves_config(make_config, "linear_waves", body))
    *_, (_, fields, _) = hos.run([0.0, 20.0])
    expected = lin.fields_at(20.0)
    def without_nyquist(a):  # HOS has no derivative at the Nyquist wavenumbers; the linear model does
        f = np.fft.rfft2(a)
        f[:, -1] = 0.0
        f[a.shape[0] // 2, :] = 0.0
        return np.fft.irfft2(f, s=a.shape)

    for name in ("eta", "w"):
        np.testing.assert_allclose(fields[name], expected[name], atol=1e-12)
    for name in ("u", "v"):
        np.testing.assert_allclose(without_nyquist(fields[name]), without_nyquist(expected[name]), atol=1e-12)


def _stokes(make_config, order, eps, wavelength=64.0):
    k = 2 * math.pi / wavelength
    a = eps / k
    body = f'spectrum = "regular"\namplitude = {a}\ntp = {2 * math.pi / math.sqrt(G * k)}\norder = {order}'
    model = NonlinearWavesModel(_waves_config(make_config, "nonlinear_waves", body, nx=64, ny=8, dx=2.0, dy=2.0))
    return model, k, a


@pytest.mark.parametrize("order", [3, 4])
def test_stokes_wave_travels_at_nonlinear_speed(make_config, order):
    """A third-order Stokes wave keeps its shape and moves at c = sqrt(g/k) (1 + (ka)^2 / 2)."""
    eps = 0.1
    model, k, a = _stokes(make_config, order, eps)
    omega = math.sqrt(G * k) * (1 + 0.5 * eps**2)
    t_end = 10 * 2 * math.pi / omega
    *_, (_, fields, scalars) = model.run([0.0, t_end])
    x = np.arange(64) * 2.0
    theta = k * x - omega * t_end
    expected = a * (np.cos(theta) + 0.5 * eps * np.cos(2 * theta) + 3 / 8 * eps**2 * np.cos(3 * theta))
    assert np.abs(fields["eta"][0] - expected).max() < 0.01 * a
    assert scalars["energy_density"] == pytest.approx(model.energy0, rel=1e-5)


def test_linear_model_misses_the_stokes_speed(make_config):
    """Sanity check that the Stokes test above actually discriminates nonlinear physics."""
    eps = 0.1
    model, k, a = _stokes(make_config, 1, eps)
    omega = math.sqrt(G * k) * (1 + 0.5 * eps**2)
    t_end = 10 * 2 * math.pi / omega
    *_, (_, fields, _) = model.run([0.0, t_end])
    first_harmonic = np.fft.rfft(fields["eta"][0])[2]  # two wavelengths in the domain
    phase_lag = (np.angle(first_harmonic) + omega * t_end + np.pi) % (2 * np.pi) - np.pi
    assert phase_lag == pytest.approx(2 * math.pi * 10 * (1 - 1 / (1 + 0.5 * eps**2)), rel=0.05)


def test_random_sea_conserves_energy(make_config):
    body = "hs = 3.0\ntp = 8.0\nspreading = 20.0\nseed = 1\norder = 3"
    model = NonlinearWavesModel(_waves_config(make_config, "nonlinear_waves", body, nx=96, ny=96, dx=5.0, dy=5.0))
    records = list(model.run([0.0, 60.0, 120.0]))
    for _, fields, scalars in records:
        assert scalars["energy_density"] == pytest.approx(model.energy0, rel=1e-3)
        assert np.all(np.isfinite(fields["u"]))
    # Nonlinearity makes crests higher than troughs are deep (positive skewness).
    eta = records[-1][1]["eta"]
    assert np.mean(eta**3) / np.mean(eta**2) ** 1.5 > 0.05


def test_ramp_starts_linear(make_config):
    body = "hs = 2.0\ntp = 6.0\nseed = 2\norder = 3\nramp_time = 30.0"
    model = NonlinearWavesModel(_waves_config(make_config, "nonlinear_waves", body))
    assert model._ramp(0.0) == 0.0
    assert model._ramp(3.0) < 1e-3
    assert model._ramp(90.0) == pytest.approx(1.0)


def test_breaking_waves_are_reported(make_config):
    model, *_ = _stokes(make_config, 6, 0.42)
    with pytest.raises(SimulationError, match="blew up"):
        list(model.run([0.0, 200.0]))


def test_nonlinear_config_validation(make_config):
    with pytest.raises(ConfigError, match="order"):
        _waves_config(make_config, "nonlinear_waves", "order = 0")
    with pytest.raises(ConfigError, match="dealias_fraction"):
        _waves_config(make_config, "nonlinear_waves", "dealias_fraction = 1.5")
    cfg = _waves_config(make_config, "nonlinear_waves", "order = 4")
    assert cfg.nonlinear_waves.depth is None  # deep water by default
    assert cfg.nonlinear_waves.kept_fraction == pytest.approx(0.4)


def test_regular_wave_is_snapped_to_the_grid(make_config, caplog):
    body = 'spectrum = "regular"\namplitude = 0.5\ntp = 6.3\norder = 2'
    model = NonlinearWavesModel(_waves_config(make_config, "nonlinear_waves", body))
    kx, ky = model.sea.regular_k
    assert kx * 256.0 / (2 * math.pi) == pytest.approx(round(kx * 256.0 / (2 * math.pi)))
    assert "snapped" in caplog.text
