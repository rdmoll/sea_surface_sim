"""Command-line interface: ``seasim run CONFIG`` and ``seasim check CONFIG``."""

from __future__ import annotations

import argparse
import logging
import sys

from seasim import __version__
from seasim.config import ConfigError, load_config
from seasim.models import SimulationError, build_model
from seasim.runner import run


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
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    level = logging.DEBUG if args.verbose else logging.WARNING if args.quiet else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")

    try:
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
    except (ConfigError, SimulationError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted; the output file holds the records written so far", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
