"""Grid sectors, hourly sector load, capacities and overload comparison.

Sectors are the cells of a regular lat/lon grid, stacked in vertical layers.
The hot loop (counting entries and occupancy per sector and time bin) lives in
a C++ extension (``atm_contrail_demo._core``); a NumPy implementation with
identical rules is kept as fallback and as reference for the parity tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

try:  # the compiled extension is optional
    from atm_contrail_demo import _core
except ImportError:  # pragma: no cover - depends on the build
    _core = None

__all__ = ["SectorGrid", "count_load", "capacities", "compare", "Comparison", "cpp_available"]


def cpp_available() -> bool:
    """True when the compiled C++ kernel can be used."""
    return _core is not None


@dataclass(frozen=True)
class SectorGrid:
    """A regular lat/lon grid with vertical layers (flight levels, FL = ft / 100)."""

    lon_min: float
    lon_max: float
    lat_min: float
    lat_max: float
    cell_deg: float = 1.0
    fl_min: float = 250.0
    fl_max: float = 450.0
    layer_fl: float = 100.0

    @property
    def n_lon(self) -> int:
        return math.ceil((self.lon_max - self.lon_min) / self.cell_deg - 1e-9)

    @property
    def n_lat(self) -> int:
        return math.ceil((self.lat_max - self.lat_min) / self.cell_deg - 1e-9)

    @property
    def n_layers(self) -> int:
        return math.ceil((self.fl_max - self.fl_min) / self.layer_fl - 1e-9)

    @property
    def n_sectors(self) -> int:
        return self.n_lon * self.n_lat * self.n_layers

    def sector_ids(self, lon, lat, altitude_ft) -> np.ndarray:
        """Sector id of each position (int64), or -1 outside the volume.

        id = (layer * n_lat + lat_index) * n_lon + lon_index
        """
        lon = np.asarray(lon, dtype=float)
        lat = np.asarray(lat, dtype=float)
        fl = np.asarray(altitude_ft, dtype=float) / 100.0

        inside = (
            (lon >= self.lon_min) & (lon < self.lon_max)
            & (lat >= self.lat_min) & (lat < self.lat_max)
            & (fl >= self.fl_min) & (fl < self.fl_max)
        )  # NaN positions compare False and end up outside
        ix = np.floor((np.where(inside, lon, self.lon_min) - self.lon_min) / self.cell_deg)
        iy = np.floor((np.where(inside, lat, self.lat_min) - self.lat_min) / self.cell_deg)
        iz = np.floor((np.where(inside, fl, self.fl_min) - self.fl_min) / self.layer_fl)
        # Guard against rounding at the upper edge of the last (partial) cell.
        ix = np.minimum(ix, self.n_lon - 1).astype(np.int64)
        iy = np.minimum(iy, self.n_lat - 1).astype(np.int64)
        iz = np.minimum(iz, self.n_layers - 1).astype(np.int64)
        ids = (iz * self.n_lat + iy) * self.n_lon + ix
        return np.where(inside, ids, -1).astype(np.int64)

    def describe(self) -> pd.DataFrame:
        """One row per sector with its bounds (for maps)."""
        ids = np.arange(self.n_sectors, dtype=np.int64)
        ix = ids % self.n_lon
        iy = (ids // self.n_lon) % self.n_lat
        iz = ids // (self.n_lon * self.n_lat)
        lon0 = self.lon_min + ix * self.cell_deg
        lat0 = self.lat_min + iy * self.cell_deg
        fl0 = self.fl_min + iz * self.layer_fl
        return pd.DataFrame(
            {
                "sector_id": ids,
                "lon_min": lon0,
                "lon_max": np.minimum(lon0 + self.cell_deg, self.lon_max),
                "lat_min": lat0,
                "lat_max": np.minimum(lat0 + self.cell_deg, self.lat_max),
                "fl_min": fl0,
                "fl_max": np.minimum(fl0 + self.layer_fl, self.fl_max),
            }
        )


# --------------------------------------------------------------------------
# Counting
# --------------------------------------------------------------------------

def _count_numpy(flight: np.ndarray, sector: np.ndarray, time_min: np.ndarray, bin_minutes: float):
    """NumPy reference of ``_core.count_sector_load`` (same rules, same output)."""
    n = len(flight)
    empty = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0))
    if n == 0:
        return empty

    same_as_prev = np.zeros(n, dtype=bool)
    same_as_prev[1:] = flight[1:] == flight[:-1]
    entered = np.ones(n, dtype=bool)  # first waypoint of a flight counts as an entry
    entered[1:] = ~same_as_prev[1:] | (sector[1:] != sector[:-1])

    inside = sector >= 0
    if not inside.any():
        return empty
    sec = sector[inside]
    start = time_min[inside]
    stop = time_min.copy()
    stop[:-1] = np.where(same_as_prev[1:], time_min[1:], time_min[:-1])
    stop = stop[inside]
    bins = np.floor(start / bin_minutes).astype(np.int64)
    entry = entered[inside]

    # Split [start, stop) at time boundaries without inventing sector entries.
    # Only segments that actually spill over need extra rows.
    boundary = (bins + 1) * bin_minutes
    duration = np.minimum(stop, boundary) - start
    crossing = np.flatnonzero(stop > boundary)
    if crossing.size:
        extra = np.ceil(stop[crossing] / bin_minutes).astype(np.int64) - bins[crossing] - 1
        idx = np.repeat(crossing, extra)
        first = np.cumsum(extra) - extra
        extra_bins = bins[idx] + 1 + np.arange(len(idx)) - np.repeat(first, extra)
        extra_duration = np.minimum(stop[idx] - extra_bins * bin_minutes, bin_minutes)
        sec = np.concatenate((sec, sec[idx]))
        bins = np.concatenate((bins, extra_bins))
        entry = np.concatenate((entry, np.zeros(len(idx), dtype=bool)))
        duration = np.concatenate((duration, extra_duration))

    # Group waypoints by (sector, bin); np.unique sorts lexicographically.
    pairs = np.stack([sec, bins], axis=1)
    uniq, inverse = np.unique(pairs, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    entries = np.bincount(inverse, weights=entry, minlength=len(uniq)).astype(np.int64)
    occupancy = np.bincount(inverse, weights=duration, minlength=len(uniq))
    return uniq[:, 0], uniq[:, 1], entries, occupancy


def count_load(
    traj: pd.DataFrame,
    grid: SectorGrid,
    bin_minutes: float = 60,
    backend: str = "auto",
) -> pd.DataFrame:
    """Entries and occupancy per sector and time bin.

    ``traj`` follows the trajectory table contract (sorted by flight_id, time).
    Returns columns ``sector_id, hour, entries, occupancy_min`` where ``hour`` is
    the start of the bin and bins are aligned on the Unix epoch. Each interval
    stays in the sector of its first waypoint and is split across time bins.
    """
    if backend not in ("auto", "cpp", "numpy"):
        raise ValueError(f"unknown backend {backend!r}")
    if not math.isfinite(bin_minutes) or bin_minutes <= 0:
        raise ValueError("bin_minutes must be finite and positive")
    if backend == "cpp" and _core is None:
        raise RuntimeError("C++ extension atm_contrail_demo._core is not built")
    use_cpp = _core is not None and backend in ("auto", "cpp")

    flight = pd.factorize(traj["flight_id"])[0].astype(np.int64)
    if (flight < 0).any() or (np.diff(flight) < 0).any():
        raise ValueError("trajectory must be sorted by flight_id, time")
    times = traj["time"].to_numpy(dtype="datetime64[ns]")
    if np.isnat(times).any() or ((flight[1:] == flight[:-1]) & (times[1:] <= times[:-1])).any():
        raise ValueError("time must be present and strictly increasing within each flight")
    sector = grid.sector_ids(
        traj["longitude"].to_numpy(), traj["latitude"].to_numpy(), traj["altitude_ft"].to_numpy()
    )
    time_min = times.astype(np.int64) / 6e10

    kernel = _core.count_sector_load if use_cpp else _count_numpy
    sec, bins, entries, occupancy = kernel(flight, sector, time_min, float(bin_minutes))

    hour = pd.Timestamp(0) + pd.to_timedelta(np.asarray(bins) * float(bin_minutes), unit="min")
    return pd.DataFrame(
        {"sector_id": sec, "hour": hour, "entries": entries, "occupancy_min": occupancy}
    )


# --------------------------------------------------------------------------
# Capacity and comparison
# --------------------------------------------------------------------------

def capacities(baseline_counts: pd.DataFrame, percentile: float = 95, factor: float = 1.1) -> pd.Series:
    """Capacity per sector: ceil(percentile of hourly entries x factor), at least 1.

    The percentile runs over the bins in which the sector has traffic (all rows
    of the count table).
    """
    p = baseline_counts.groupby("sector_id")["entries"].quantile(percentile / 100.0)
    cap = np.ceil(np.round(p * factor, 9)).clip(lower=1).astype(np.int64)
    cap.name = "capacity"
    return cap


@dataclass
class Comparison:
    """Result of :func:`compare`: a per sector-hour table and a summary dict."""

    table: pd.DataFrame
    summary: dict


def compare(
    baseline_counts: pd.DataFrame,
    scenario_counts: pd.DataFrame,
    capacity: pd.Series,
    default_capacity: int = 1,
) -> Comparison:
    """Compare baseline and scenario entries against the sector capacities.

    A sector without capacity (no baseline traffic) gets ``default_capacity``.
    When available, occupancy is reported separately. Only entries determine overload.
    """
    keys = ["sector_id", "hour"]
    measures = ["entries"]
    if "occupancy_min" in baseline_counts and "occupancy_min" in scenario_counts:
        measures.append("occupancy_min")
    b = baseline_counts[keys + measures].rename(columns={m: f"baseline_{m}" for m in measures})
    s = scenario_counts[keys + measures].rename(columns={m: f"scenario_{m}" for m in measures})
    t = b.merge(s, on=keys, how="outer").fillna(0)
    t[["baseline_entries", "scenario_entries"]] = t[["baseline_entries", "scenario_entries"]].astype(np.int64)
    t["capacity"] = t["sector_id"].map(capacity).fillna(default_capacity).astype(np.int64)
    t["baseline_overload"] = t["baseline_entries"] > t["capacity"]
    t["scenario_overload"] = t["scenario_entries"] > t["capacity"]
    t["newly_overloaded"] = t["scenario_overload"] & ~t["baseline_overload"]
    t["delta_entries"] = t["scenario_entries"] - t["baseline_entries"]
    if "occupancy_min" in measures:
        t["delta_occupancy_min"] = t["scenario_occupancy_min"] - t["baseline_occupancy_min"]
    t = t.sort_values(keys).reset_index(drop=True)

    excess_b = (t["baseline_entries"] - t["capacity"]).clip(lower=0)
    excess_s = (t["scenario_entries"] - t["capacity"]).clip(lower=0)
    summary = {
        "n_overloaded_sector_hours_baseline": int(t["baseline_overload"].sum()),
        "n_overloaded_sector_hours_scenario": int(t["scenario_overload"].sum()),
        "newly_overloaded": int(t["newly_overloaded"].sum()),
        "resolved_overloaded": int((t["baseline_overload"] & ~t["scenario_overload"]).sum()),
        "max_excess_baseline": int(excess_b.max()) if len(t) else 0,
        "max_excess_scenario": int(excess_s.max()) if len(t) else 0,
        "total_entries_baseline": int(t["baseline_entries"].sum()),
        "total_entries_scenario": int(t["scenario_entries"].sum()),
        "total_entries_delta": int(t["delta_entries"].sum()),
    }
    if "occupancy_min" in measures:
        summary.update(
            total_occupancy_min_baseline=float(t["baseline_occupancy_min"].sum()),
            total_occupancy_min_scenario=float(t["scenario_occupancy_min"].sum()),
            total_occupancy_min_delta=float(t["delta_occupancy_min"].sum()),
        )
    return Comparison(table=t, summary=summary)
