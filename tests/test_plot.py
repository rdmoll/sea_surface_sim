import pytest

pytest.importorskip("matplotlib")

from seasim.cli import main  # noqa: E402
from seasim.plot import ALL_KINDS, plot_results  # noqa: E402
from seasim.runner import run  # noqa: E402

SW = """
[physics]
latitude = 45.0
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


@pytest.fixture
def sw_result(make_config, tmp_path):
    return run(make_config(SW, duration=600.0, interval=200.0), output_file=tmp_path / "sw.nc")


def test_all_kinds_written(sw_result, tmp_path):
    out = tmp_path / "plots"
    written = plot_results(sw_result, kinds=ALL_KINDS, times=[0.0, 600.0], points=[(5000.0, 5000.0)], out_dir=out)
    names = sorted(p.name for p in written)
    assert "sw_diagnostics.png" in names
    assert "sw_hovmoller.png" in names
    assert "sw_points.png" in names
    assert {"sw_eta_t000000000s.png", "sw_eta_t000000600s.png"} <= set(names)
    assert any(n.startswith("sw_speed_") for n in names)
    assert any(n.startswith("sw_eta.") and n.endswith((".gif", ".mp4")) for n in names)
    assert all(p.exists() and p.stat().st_size > 1000 for p in written)


def test_points_skipped_without_probes(sw_result, tmp_path):
    written = plot_results(sw_result, kinds=["points", "timeseries"], out_dir=tmp_path)
    assert [p.name for p in written] == ["sw_diagnostics.png"]


def test_linear_waves_plots(make_config, tmp_path):
    cfg = make_config("[linear_waves]\nhs = 1.0\ntp = 5.0\nseed = 1", model="linear_waves",
                      nx=32, ny=32, dx=4.0, dy=4.0, duration=4.0, interval=2.0)
    path = run(cfg, output_file=tmp_path / "w.nc")
    written = plot_results(path, out_dir=tmp_path, fmt="svg")
    assert {p.name for p in written} == {
        "w_eta_t000000004s.svg", "w_speed_t000000004s.svg", "w_diagnostics.svg", "w_hovmoller.svg",
    }


def test_cli_plot(sw_result, tmp_path, capsys):
    assert main(["plot", str(sw_result), "-k", "map", "-o", str(tmp_path / "p")]) == 0
    assert "sw_eta_t000000600s.png" in capsys.readouterr().out
    # A probe on land is a user error, reported without a traceback.
    assert main(["plot", str(sw_result), "-k", "points", "-p", "19500,5000"]) == 1
    assert "on land" in capsys.readouterr().err
    # Malformed probe point is rejected by the argument parser.
    with pytest.raises(SystemExit):
        main(["plot", str(sw_result), "-p", "oops"])


def test_animation_fps(sw_result, tmp_path, capsys):
    from PIL import Image

    out = tmp_path / "anim"
    plot_results(sw_result, kinds=["animation"], out_dir=out, fps=2.5)
    gif = out / "sw_eta.gif"
    if gif.exists():  # without ffmpeg the animation is a GIF; check its frame duration
        assert Image.open(gif).info["duration"] == pytest.approx(400, abs=10)
    with pytest.raises(ValueError, match="fps"):
        plot_results(sw_result, kinds=["animation"], out_dir=out, fps=0)
    with pytest.raises(SystemExit):
        main(["plot", str(sw_result), "--fps", "-1"])
    assert "must be > 0" in capsys.readouterr().err
