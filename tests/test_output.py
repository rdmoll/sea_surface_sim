import netCDF4
import numpy as np
import pytest

from seasim.cli import main
from seasim.runner import run

SW = """
[shallow_water]
min_depth = 1.0
[bathymetry]
type = "slope"
depth_start = 30.0
depth_end = -5.0
[initial_condition]
type = "gaussian"
amplitude = 0.3
radius = 3000.0
x0 = 6000.0
"""


def test_shallow_water_netcdf(make_config, tmp_path):
    cfg = make_config(SW, duration=600.0, interval=200.0)
    path = run(cfg, output_file=tmp_path / "out.nc")
    with netCDF4.Dataset(path) as nc:
        assert nc.Conventions == "CF-1.8"
        assert "[bathymetry]" in nc.configuration_toml
        assert nc.dimensions["time"].isunlimited()
        np.testing.assert_allclose(nc["time"][:], [0, 200, 400, 600])
        assert nc["time"].units.startswith("seconds since 2000-01-01")
        assert nc["eta"].shape == (4, 10, 20)
        assert nc["eta"].dtype == np.float32
        land = nc["land_mask"][:].astype(bool)
        assert land.any()
        eta = nc["eta"][-1]
        assert np.ma.getmaskarray(eta)[land].all()  # land is written as missing
        assert not np.ma.getmaskarray(eta)[~land].any()
        vol = nc["volume_anomaly"][:]
        np.testing.assert_allclose(vol, vol[0], rtol=1e-6)


def test_refuses_to_overwrite(make_config, tmp_path):
    out = tmp_path / "out.nc"
    out.write_text("keep me")
    cfg = make_config(SW)
    with pytest.raises(FileExistsError):
        run(cfg, output_file=out)
    assert out.read_text() == "keep me"


def test_cli_run_linear_waves(tmp_path):
    config = tmp_path / "waves.toml"
    config.write_text(
        """
[simulation]
model = "linear_waves"
duration = 10.0
[output]
file = "results/waves.nc"
interval = 5.0
precision = "float64"
[grid]
nx = 64
ny = 32
dx = 5.0
dy = 5.0
[linear_waves]
hs = 1.0
tp = 6.0
seed = 3
"""
    )
    assert main(["-q", "run", str(config)]) == 0
    out = tmp_path / "results" / "waves.nc"  # resolved relative to the config file
    with netCDF4.Dataset(out) as nc:
        assert set(nc.variables) >= {"time", "x", "y", "eta", "u", "v", "w", "hs_estimate"}
        assert nc["eta"].shape == (3, 32, 64)
        assert nc["eta"].dtype == np.float64
    assert main(["-q", "run", str(config)]) == 1  # exists, no --overwrite
    assert main(["-q", "run", str(config), "--overwrite"]) == 0


def test_cli_reports_config_errors(tmp_path, capsys):
    config = tmp_path / "bad.toml"
    config.write_text("[simulation]\nmodel = 'ocean'\nduration = 1.0\n[grid]\nnx=1\nny=1\ndx=1.0\ndy=1.0\n")
    assert main(["check", str(config)]) == 1
    assert "must be one of" in capsys.readouterr().err
