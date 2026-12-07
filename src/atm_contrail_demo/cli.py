"""Command-line entry point: ``atm-contrail-demo run``."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace

from .config import Scenario
from .pipeline import run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atm-contrail-demo",
        description="Sector-load impact of contrail avoidance by flight-level changes.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="run the full pipeline and write the report")
    p.add_argument("--weather", choices=["era5", "synthetic"], default="era5")
    p.add_argument("--n-flights", type=int, default=None, help="number of synthetic flights")
    p.add_argument("--date", default=None, help="day to simulate, YYYY-MM-DD (UTC)")
    p.add_argument("--out", default="outputs", help="output directory")
    p.add_argument("--cache-dir", default="data/era5", help="ERA5 cache directory")
    p.add_argument(
        "--light",
        action="store_true",
        help="quick version: evening departures only (17:00-21:00 UTC), 4 h contrail "
        "lifetime, about 11 hours of weather to download instead of 40",
    )
    p.add_argument("-q", "--quiet", action="store_true", help="no progress output")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    scenario = Scenario()
    if args.n_flights is not None:
        scenario = replace(scenario, n_flights=args.n_flights)
    if args.date is not None:
        scenario = replace(scenario, date=args.date)
    result = run(
        scenario,
        weather=args.weather,
        out_dir=args.out,
        cache_dir=args.cache_dir,
        progress=not args.quiet,
        light=args.light,
    )
    print(json.dumps(result.summary, indent=2))
    print(f"\nReport: {result.files['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
