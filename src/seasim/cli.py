"""Command-line interface: ``seasim run CONFIG`` and ``seasim check CONFIG``."""

from __future__ import annotations

import argparse
import logging
import sys

from seasim import __version__
from seasim.config import ConfigError, load_config
from seasim.models import SimulationError, build_model
from seasim.plot import ALL_KINDS, DEFAULT_KINDS, plot_results
from seasim.runner import run


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from None
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {text}")
    return value


def parse_point(text: str) -> tuple[float, float]:
    try:
        x, y = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected X,Y in metres, got {text!r}") from None
    return x, y


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="seasim", description="Sea surface hydrodynamics simulator.")
    p.add_argument("--version", action="version", version=f"seasim {__version__}")
    p.add_argument("-v", "--verbose", action="store_true", help="show debug messages")
    p.add_argument("-q", "--quiet", action="store_true", help="show warnings and errors only")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run a simulation")
    r.add_argument("config", help="TOML configuration file")
    r.add_argument("-o", "--output", help="output NetCDF file (overrides [output] file)")
    r.add_argument("--overwrite", action="store_true", default=None, help="replace an existing output file")

    c = sub.add_parser("check", help="validate a configuration and print the derived run settings")
    c.add_argument("config", help="TOML configuration file")

    pl = sub.add_parser(
        "plot",
        help="plot a result file (needs matplotlib)",
        description="Plot a seasim NetCDF result file. Images are written next to it unless --out-dir is given.",
    )
    pl.add_argument("results", help="NetCDF file written by 'seasim run'")
    pl.add_argument(
        "-k", "--kind", action="append", choices=ALL_KINDS, dest="kinds",
        help="plot kind; repeat for several (default: all except animation)",
    )
    pl.add_argument(
        "-t", "--time", action="append", type=float, dest="times", metavar="SECONDS",
        help="time for map/speed plots, in seconds (nearest record; repeatable; default: last)",
    )
    pl.add_argument(
        "-p", "--point", action="append", type=parse_point, default=[], dest="points", metavar="X,Y",
        help="probe location in metres for the 'points' plot (repeatable, up to 8)",
    )
    pl.add_argument("--y", type=float, dest="hovmoller_y", metavar="METRES",
                    help="y position of the Hovmoller section (default: domain centre)")
    pl.add_argument("-o", "--out-dir", help="directory for the images")
    pl.add_argument("--format", default="png", choices=["png", "pdf", "svg"], help="image format")
    pl.add_argument("--dpi", type=int, default=150)
    pl.add_argument("--fps", type=_positive_float, default=10.0,
                    help="animation frame rate, one frame per output record (default: 10)")
    pl.add_argument("--show", action="store_true", help="also open the figures in a window")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    level = logging.DEBUG if args.verbose else logging.WARNING if args.quiet else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")

    try:
        if args.command == "plot":
            written = plot_results(
                args.results, kinds=args.kinds or DEFAULT_KINDS, times=args.times, points=args.points,
                hovmoller_y=args.hovmoller_y, out_dir=args.out_dir, fmt=args.format, dpi=args.dpi,
                show=args.show, fps=args.fps,
            )
            for path in written:
                print(path)
            return 0
        cfg = load_config(args.config)
        if args.command == "check":
            model = build_model(cfg)
            print(f"configuration OK: model {model.name}, grid {cfg.grid.nx} x {cfg.grid.ny}, "
                  f"{cfg.n_outputs + 1} output records")
            for line in model.describe():
                print(f"  {line}")
            print(f"  output file: {cfg.resolve_path(cfg.output.file)}")
            return 0
        run(cfg, output_file=args.output, overwrite=args.overwrite)
        return 0
    except (ConfigError, SimulationError, FileExistsError, FileNotFoundError, ImportError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted; the output file holds the records written so far", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
