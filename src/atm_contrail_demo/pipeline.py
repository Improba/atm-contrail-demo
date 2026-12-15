"""End-to-end pipeline: traffic, weather, contrails, avoidance, sector load, outputs."""

from __future__ import annotations

import json
import logging
import math
import platform
import time
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from pycontrails.physics import units

from . import contrails
from .avoidance import CO2_EF20_J_PER_KG_CO2, AvoidanceResult, plan_avoidance
from .config import Scenario
from .met import DEFAULT_MARGIN_DEG, default_humidity_scaling, load_era5, synthetic_met
from .sectors import (
    Comparison,
    SectorGrid,
    capacities,
    compare,
    count_load,
    cpp_available,
)
from .so6 import write_so6
from .traffic import generate_traffic

log = logging.getLogger(__name__)

#: Time step of the decimated SO6 export (seconds).
SO6_DECIMATE_SECONDS = 60.0

#: Departure window (UTC hours, start inclusive, end exclusive) of the light version.
LIGHT_DEPARTURES = (17, 21)
#: Contrail lifetime followed in the light version.
LIGHT_MAX_AGE = np.timedelta64(4, "h")


@dataclass
class RunResult:
    """Everything produced by :func:`run`."""

    scenario: Scenario
    traffic: pd.DataFrame
    baseline: contrails.ContrailResult
    avoidance: AvoidanceResult
    grid: SectorGrid
    counts_baseline: pd.DataFrame
    counts_avoidance: pd.DataFrame
    capacity: pd.Series
    comparison: Comparison
    summary: dict
    timings: dict[str, float] = field(default_factory=dict)
    out_dir: Path | None = None
    files: dict[str, Path] = field(default_factory=dict)


def weather_window(traffic: pd.DataFrame) -> tuple[tuple[float, float, float, float], pd.Timestamp]:
    """Weather area and end time needed for ``traffic``.

    Returns ``(bbox, end)`` with ``bbox = (lon_min, lon_max, lat_min, lat_max)`` (the
    order used by :func:`atm_contrail_demo.met.load_era5`): the traffic extent rounded
    outward to whole degrees, and the last traffic time rounded up to the hour.
    """
    bbox = (
        float(math.floor(traffic["longitude"].min())),
        float(math.ceil(traffic["longitude"].max())),
        float(math.floor(traffic["latitude"].min())),
        float(math.ceil(traffic["latitude"].max())),
    )
    return bbox, pd.Timestamp(traffic["time"].max()).ceil("h")


def _evening_only(traffic: pd.DataFrame) -> pd.DataFrame:
    """Keep the flights departing within LIGHT_DEPARTURES (UTC)."""
    first = traffic.groupby("flight_id", sort=False)["time"].transform("min")
    keep = (first.dt.hour >= LIGHT_DEPARTURES[0]) & (first.dt.hour < LIGHT_DEPARTURES[1])
    return traffic[keep].reset_index(drop=True)


def _step(timings: dict[str, float], name: str, tic: float, progress: bool) -> float:
    now = time.perf_counter()
    timings[name] = round(now - tic, 3)
    if progress:
        print(f"[{sum(timings.values()):7.1f} s] {name}: {timings[name]:.1f} s", flush=True)
    log.info("%s: %.2f s", name, timings[name])
    return now


def run(
    scenario: Scenario,
    *,
    traffic: pd.DataFrame | None = None,
    met=None,
    rad=None,
    cache_dir: str | Path = "data/era5",
    out_dir: str | Path = "outputs",
    weather: str = "era5",
    progress: bool = True,
    light: bool = False,
) -> RunResult:
    """Run the whole study for ``scenario`` and write the outputs to ``out_dir``.

    ``traffic`` (a trajectory table) replaces the generated traffic when given.
    ``met`` and ``rad`` replace the weather when given; otherwise ``weather`` picks
    ERA5 (``"era5"``) or the small analytic field of the tests (``"synthetic"``).

    ``light=True`` is a quick version for a first look: only flights departing between
    LIGHT_DEPARTURES (UTC) are kept and contrails are followed for LIGHT_MAX_AGE instead
    of 12 h, so about 11 hours of weather are needed instead of about 40.
    """
    if weather not in ("era5", "synthetic"):
        raise ValueError(f"unknown weather {weather!r}")
    if (met is None) != (rad is None):
        raise ValueError("met and rad must be supplied together")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    tic = time.perf_counter()

    # 1. Traffic
    traffic_source = "generated" if traffic is None else "given"
    if traffic is None:
        if scenario.n_flights <= 0:
            raise ValueError("n_flights must be positive")
        traffic = generate_traffic(scenario)
    if light:
        traffic = _evening_only(traffic)
    if traffic.empty:
        raise ValueError("No departures between 17:00 and 21:00 UTC" if light else "Empty traffic")
    max_age = LIGHT_MAX_AGE if light else np.timedelta64(12, "h")
    tic = _step(timings, "traffic", tic, progress)

    # 2. Weather
    weather_used = "given"
    if met is None:
        bbox, end = weather_window(traffic)
        start = traffic["time"].min().floor("h")
        pad = pd.Timedelta(max_age)
        if weather == "era5":
            met, rad = load_era5(start, end, bbox, cache_dir, pad_after=pad)
        else:
            # Cover entire routes, including airports outside the sector grid.
            first = start - pd.Timedelta(hours=1)
            hours = int((end + pad - first) / pd.Timedelta(hours=1)) + 1
            west, east, south, north = bbox
            margin = DEFAULT_MARGIN_DEG
            met, rad = synthetic_met(
                first, hours=hours,
                longitudes=np.arange(max(-180, west - margin), min(179, east + margin) + 1),
                latitudes=np.arange(max(-90, south - margin), min(90, north + margin) + 1),
            )
        weather_used = weather
    settings = _run_settings(traffic, traffic_source, light, max_age, met)
    tic = _step(timings, "weather", tic, progress)

    # 3. Baseline contrails
    def evaluate(table):
        return contrails.evaluate(table, met, rad, max_age=max_age, strict=True)

    baseline = evaluate(traffic)
    tic = _step(timings, "contrails_baseline", tic, progress)

    # 4. Avoidance
    avoid = plan_avoidance(
        traffic,
        baseline,
        evaluator=evaluate,
        offsets_ft=scenario.offsets_ft,
    )
    tic = _step(timings, "avoidance", tic, progress)

    # 5. Sector load
    grid = SectorGrid(
        lon_min=scenario.lon_min,
        lon_max=scenario.lon_max,
        lat_min=scenario.lat_min,
        lat_max=scenario.lat_max,
        cell_deg=scenario.cell_deg,
        fl_min=scenario.fl_min,
        fl_max=scenario.fl_max,
        layer_fl=scenario.layer_fl,
    )
    counts_b = count_load(traffic, grid)
    counts_a = count_load(avoid.traj, grid)
    cap = capacities(
        counts_b, percentile=scenario.capacity_percentile, factor=scenario.capacity_factor
    )
    comparison = compare(counts_b, counts_a, cap)
    tic = _step(timings, "sectors", tic, progress)

    # 6. Outputs
    files = {
        "summary": out / "summary.json",
        "decisions": out / "decisions.csv",
        "sector_comparison": out / "sector_comparison.csv",
        "so6_baseline": out / "baseline.so6",
        "so6_avoidance": out / "avoidance.so6",
        "report": out / "report.html",
        "sensitivity": out / "sensitivity.csv",
    }
    avoid.decisions.to_csv(files["decisions"], index=False)
    comparison.table.to_csv(files["sector_comparison"], index=False)
    write_so6(traffic, files["so6_baseline"], decimate_seconds=SO6_DECIMATE_SECONDS)
    write_so6(avoid.traj, files["so6_avoidance"], decimate_seconds=SO6_DECIMATE_SECONDS)
    tic = _step(timings, "exports", tic, progress)

    summary = _summary(
        scenario, traffic, baseline, avoid, grid, comparison, timings, weather_used
    )
    summary["run_settings"] = settings
    result = RunResult(
        scenario=scenario,
        traffic=traffic,
        baseline=baseline,
        avoidance=avoid,
        grid=grid,
        counts_baseline=counts_b,
        counts_avoidance=counts_a,
        capacity=cap,
        comparison=comparison,
        summary=summary,
        timings=timings,
        out_dir=out,
        files=files,
    )

    # 7. Sensitivity: other climate metrics, capacity rules and sector geometries,
    # reusing the option evaluations of step 4 (no new contrail model run).
    from .sensitivity import run_sensitivity, summarise

    sens = run_sensitivity(result, evaluator=evaluate)
    sens.to_csv(files["sensitivity"], index=False)
    summary["sensitivity"] = summarise(sens)
    tic = _step(timings, "sensitivity", tic, progress)

    from .report import write_report  # local import: report imports this module's types

    write_report(result, files["report"])
    tic = _step(timings, "report", tic, progress)
    summary["timings_s"] = dict(timings)
    files["summary"].write_text(json.dumps(summary, indent=2, default=_json_default))
    return result


def _run_settings(traffic, traffic_source, light, max_age, met) -> dict:
    """Record actual model inputs, including choices absent from Scenario."""
    data = met.data
    pressure = units.ft_to_pl(traffic["altitude_ft"].to_numpy())
    segment = traffic["flight_id"].eq(traffic["flight_id"].shift(-1)).fillna(False)
    return {
        "traffic_source": traffic_source,
        "light": light,
        "max_age_hours": int(max_age / np.timedelta64(1, "h")),
        "met_start_utc": str(pd.Timestamp(data.time.values.min())),
        "met_end_utc": str(pd.Timestamp(data.time.values.max())),
        "longitude_deg": [float(data.longitude.min()), float(data.longitude.max())],
        "latitude_deg": [float(data.latitude.min()), float(data.latitude.max())],
        "pressure_levels_hpa": data.level.values.tolist(),
        "humidity_scaling": default_humidity_scaling(met).description,
        "fuel_below_grid": "ISA temperature, zero wind",
        "baseline_segments": int(segment.sum()),
        "baseline_segments_below_grid": int((segment & (pressure > float(data.level.max()))).sum()),
        "co2_ef20_J_per_kg_co2": CO2_EF20_J_PER_KG_CO2,
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("pycontrails", "numpy", "pandas", "xarray", "scipy")},
        },
    }


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (pd.Timestamp, np.datetime64)):
        return str(obj)
    raise TypeError(f"not serialisable: {type(obj)}")


def _summary(scenario, traffic, baseline, avoid, grid, comparison, timings, weather_used) -> dict:
    pf = baseline.per_flight
    warming = int((pf["contrail_ef_J"] > 0).sum())
    forming = int((pf["contrail_length_m"] > 0).sum())
    sc = asdict(scenario)
    sc["offsets_ft"] = list(scenario.offsets_ft)
    return {
        "scenario": sc,
        "weather": weather_used,
        "backend": "cpp" if cpp_available() else "numpy",
        "n_flights": int(traffic["flight_id"].nunique()),
        "n_waypoints": int(len(traffic)),
        "contrails": {
            "n_flights_forming_contrails": forming,
            "n_flights_warming": warming,
            "total_ef_J": float(pf["contrail_ef_J"].sum()),
            "total_length_km": float(pf["contrail_length_m"].sum() / 1000.0),
        },
        "avoidance": avoid.summary,
        "sectors": {
            **comparison.summary,
            "n_sectors": int(grid.n_sectors),
            "n_sector_hours": int(len(comparison.table)),
        },
        "timings_s": dict(timings),
    }
