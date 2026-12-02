import math

import numpy as np
import pytest

from seasim.models import ShallowWaterModel, SimulationError


def _advance(model, duration):
    dt, n = model.time_step(duration)
    for _ in range(n):
        model.step(dt)


def test_lake_at_rest_stays_at_rest(make_config):
    """Still water over uneven bathymetry with an island must not start moving."""
    cfg = make_config(
        """
[physics]
coriolis_f0 = 1e-4
[shallow_water]
viscosity = 10.0
[bathymetry]
type = "seamount"
depth = 50.0
height = 60.0
radius = 3000.0
""",
        nx=30,
        ny=30,
    )
    model = ShallowWaterModel(cfg)
    assert (~model.wet).any(), "test needs an island"
    _advance(model, 3600.0)
    for field in model.state:
        assert np.abs(field).max() == 0.0


@pytest.mark.parametrize("scheme", ["rk3", "rk4"])
@pytest.mark.parametrize("boundary", ["wall", "periodic"])
def test_volume_is_conserved(make_config, scheme, boundary):
    cfg = make_config(
        f"""
[physics]
latitude = 50.0
[shallow_water]
time_scheme = "{scheme}"
boundary_x = "{boundary}"
boundary_y = "{boundary}"
viscosity = 20.0
[bathymetry]
type = "seamount"
depth = 40.0
height = 50.0
radius = 4000.0
x0 = 10000.0
y0 = 8000.0
[initial_condition]
type = "gaussian"
amplitude = 0.5
radius = 5000.0
x0 = 25000.0
y0 = 15000.0
""",
        nx=40,
        ny=30,
    )
    model = ShallowWaterModel(cfg)
    volume0 = model.state[0].sum()
    _advance(model, 2 * 3600.0)
    assert abs(model.state[0]).max() > 1e-3  # something actually happened
    assert model.state[0].sum() == pytest.approx(volume0, rel=1e-10)


def test_gravity_wave_period(make_config):
    """A linear standing wave in a periodic channel oscillates at omega = sqrt(g h) k."""
    depth, nx, dx = 100.0, 64, 1000.0
    cfg = make_config(
        f"""
[shallow_water]
nonlinear = false
quadratic_drag = 0.0
boundary_x = "periodic"
boundary_y = "periodic"
[bathymetry]
depth = {depth}
[initial_condition]
type = "seiche"
amplitude = 0.01
mode_x = 1
""",
        nx=nx,
        ny=1,
        dx=dx,
    )
    model = ShallowWaterModel(cfg)
    k = 2 * math.pi / (nx * dx)
    # Dispersion relation of the discrete C-grid operator (tends to sqrt(gh) k as dx -> 0).
    omega = math.sqrt(9.81 * depth) * 2 * math.sin(k * dx / 2) / dx
    period = 2 * math.pi / omega
    _advance(model, period / 2)  # half a period: the pattern should be exactly inverted
    eta0 = 0.01 * np.cos(k * (np.arange(nx) + 0.5) * dx)
    np.testing.assert_allclose(model.state[0][0], -eta0, atol=1e-6)


def test_wind_setup_matches_analytic(make_config):
    """Steady wind over a closed channel tilts the surface by tau / (rho g h)."""
    depth, length, u10 = 10.0, 100e3, 15.0
    cfg = make_config(
        f"""
[shallow_water]
nonlinear = false
quadratic_drag = 0.0
linear_drag = 2e-4
boundary_x = "wall"
boundary_y = "periodic"
[bathymetry]
depth = {depth}
[wind]
u10 = {u10}
""",
        nx=50,
        ny=1,
        dx=length / 50,
    )
    model = ShallowWaterModel(cfg)
    _advance(model, 3 * 86400.0)
    eta = model.state[0][0]
    tau = 1.225 * 1.3e-3 * u10**2
    expected_slope = tau / (1025.0 * 9.81 * depth)
    slope = np.polyfit(model.cfg.grid.dx * (np.arange(50) + 0.5), eta, 1)[0]
    assert slope == pytest.approx(expected_slope, rel=1e-3)
    assert abs(eta.sum()) < 1e-10  # set-up and set-down balance


def test_sponge_absorbs_waves(make_config):
    base = """
[shallow_water]
boundary_y = "periodic"
quadratic_drag = 0.0
{sponge}
[bathymetry]
depth = 50.0
[initial_condition]
type = "gaussian"
amplitude = 0.2
radius = 3000.0
"""
    energies = []
    for sponge in ("", "sponge_width = 15\nsponge_rate = 5e-3\nsponge_sides = ['west', 'east']"):
        cfg = make_config(base.format(sponge=sponge), nx=80, ny=4, duration=6000.0, interval=6000.0)
        model = ShallowWaterModel(cfg)
        *_, (_, _, scalars) = model.run([0.0, 6000.0])
        energies.append(scalars["energy"])
    assert energies[1] < 0.05 * energies[0]


def test_instability_is_reported(make_config):
    cfg = make_config(
        """
[shallow_water]
dt = 500.0
[bathymetry]
depth = 100.0
[initial_condition]
type = "gaussian"
amplitude = 1.0
radius = 2000.0
""",
        duration=20000.0,
        interval=20000.0,
    )
    model = ShallowWaterModel(cfg)
    with pytest.raises(SimulationError):
        list(model.run([0.0, 20000.0]))
