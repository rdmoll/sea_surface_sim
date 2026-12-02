import math

import numpy as np
import pytest

from seasim.models import LinearWavesModel
from seasim.models.linear_waves import cos2s_spreading, jonswap

WAVES = """
[linear_waves]
hs = {hs}
tp = 8.0
direction = 45.0
spreading = 20.0
depth = {depth}
seed = 1
"""


def _model(make_config, hs=2.0, depth=200.0, n=256, dx=4.0):
    cfg = make_config(WAVES.format(hs=hs, depth=depth), model="linear_waves", nx=n, ny=n, dx=dx, dy=dx)
    return LinearWavesModel(cfg)


def test_jonswap_integrates_to_hs():
    f = np.linspace(0, 3, 300_001)
    m0 = np.sum(jonswap(f, hs=3.0, tp=9.0, gamma=3.3)) * (f[1] - f[0])
    assert 4 * math.sqrt(m0) == pytest.approx(3.0, rel=1e-4)


@pytest.mark.parametrize("s", [0.0, 2.0, 15.0, 100.0])
def test_spreading_is_normalised(s):
    theta = np.linspace(-np.pi, np.pi, 100_001)
    integral = np.sum(cos2s_spreading(theta, 0.3, s)[:-1]) * (theta[1] - theta[0])
    assert integral == pytest.approx(1.0, rel=1e-6)


def test_field_has_requested_hs(make_config):
    model = _model(make_config)
    assert model.hs_resolved == pytest.approx(2.0, rel=0.02)
    eta = model.fields_at(0.0)["eta"]
    assert 4 * eta.std() == pytest.approx(model.hs_resolved, rel=0.03)


def test_waves_travel_in_requested_direction(make_config):
    model = _model(make_config)
    u = model.fields_at(0.0)["u"]
    v = model.fields_at(0.0)["v"]
    eta = model.fields_at(0.0)["eta"]
    # Orbital velocity is in phase with elevation along the propagation direction.
    flux_dir = math.degrees(math.atan2(np.mean(eta * v), np.mean(eta * u)))
    assert flux_dir == pytest.approx(45.0, abs=3.0)


def test_w_is_time_derivative_of_eta(make_config):
    model = _model(make_config)
    dt = 1e-3
    deta_dt = (model.fields_at(5 + dt)["eta"] - model.fields_at(5 - dt)["eta"]) / (2 * dt)
    np.testing.assert_allclose(model.fields_at(5.0)["w"], deta_dt, atol=1e-5)


def test_seed_is_reproducible(make_config):
    a = _model(make_config).fields_at(3.0)["eta"]
    b = _model(make_config).fields_at(3.0)["eta"]
    np.testing.assert_array_equal(a, b)


def test_coarse_grid_warns(make_config, caplog):
    model = _model(make_config, n=16, dx=40.0)  # Nyquist wavelength 80 m < peak wavelength ~100 m
    assert model.hs_resolved < 1.9
    assert "resolves only" in caplog.text
