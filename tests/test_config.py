import math

import pytest

from seasim.config import ConfigError, load_config, parse_config

from .conftest import EXAMPLES


@pytest.mark.parametrize("name", ["storm_surge.toml", "wind_waves.toml"])
def test_examples_load(name):
    cfg = load_config(EXAMPLES / name)
    assert cfg.base_dir == EXAMPLES
    assert cfg.source_text.startswith("#")


def test_defaults_and_latitude(make_config):
    cfg = make_config("[physics]\nlatitude = 30.0")
    assert cfg.shallow_water.time_scheme == "rk4"
    assert cfg.physics.f0 == pytest.approx(2 * 7.2921e-5 * math.sin(math.radians(30)))
    assert cfg.n_outputs == 2


def test_integer_accepted_for_float(make_config):
    cfg = make_config("[wind]\nu10 = 10")
    assert isinstance(cfg.wind.u10, float)


@pytest.mark.parametrize(
    "extra, message",
    [
        ("[wind]\nspeed = 3.0", "unknown key"),
        ("[winds]\nu10 = 3.0", "unknown section"),
        ("[shallow_water]\ntime_scheme = 'euler'", "must be one of"),
        ("[shallow_water]\ncfl = 2.0", "cfl"),
        ("[grid2]", "unknown section"),
        ("[physics]\nlatitude = 30.0\ncoriolis_f0 = 1e-4", "not both"),
        ("[shallow_water]\nsponge_width = 3\nboundary_y = 'periodic'\nsponge_sides = ['north']", "periodic"),
        ("[bathymetry]\ntype = 'file'", "bathymetry.file"),
        ("[grid]\nnx = 3", "Cannot declare|already|invalid TOML"),
    ],
)
def test_invalid_values_rejected(make_config, extra, message):
    with pytest.raises(ConfigError, match=message):
        make_config(extra)


def test_bool_not_accepted_as_number(make_config):
    with pytest.raises(ConfigError, match="must be a number"):
        make_config("[wind]\nu10 = true")


def test_duration_must_be_multiple_of_interval(make_config):
    with pytest.raises(ConfigError, match="multiple"):
        make_config(duration=100.0, interval=30.0)


def test_missing_required():
    with pytest.raises(ConfigError, match=r"missing required section \[grid\]"):
        parse_config("[simulation]\nmodel = 'shallow_water'\nduration = 1.0")
    with pytest.raises(ConfigError, match="missing required key"):
        parse_config("[simulation]\nmodel = 'shallow_water'\nduration = 1.0\n[grid]\nnx = 2\nny = 2\ndx = 1.0")
