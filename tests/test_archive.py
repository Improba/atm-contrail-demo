"""Replay the archived moves offline. This checks traffic and load, not ERA5 forcing."""

import json
from pathlib import Path

import pandas as pd

from atm_contrail_demo.avoidance import _Window, _cruise_bounds, _offset_delta
from atm_contrail_demo.config import Scenario
from atm_contrail_demo.sectors import SectorGrid, capacities, compare, count_load
from atm_contrail_demo.traffic import generate_traffic

ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "2024-01-15"


def test_archived_sector_entries():
    summary = json.loads((ARCHIVE / "summary.json").read_text())
    s = Scenario(**summary["scenario"])
    traffic = generate_traffic(s)
    decisions = pd.read_csv(ARCHIVE / "decisions.csv", parse_dates=["window_start", "window_end"])
    moves = decisions[decisions.chosen_offset_ft != 0].set_index("flight_id")
    assert len(moves) == 243

    altitude = traffic.altitude_ft.to_numpy(copy=True)
    rows = traffic.groupby("flight_id").indices
    for fid, move in moves.iterrows():
        idx = rows[fid]
        t = traffic.time.iloc[idx].to_numpy()
        a, b, level = _cruise_bounds(t, altitude[idx])
        window = _Window(move.window_start, move.window_end, pd.Timestamp(t[a]),
                         pd.Timestamp(t[b]), level)
        delta = _offset_delta(t, window, move.chosen_offset_ft, 1000, 1500)
        assert delta is not None, fid
        altitude[idx] += delta

    grid = SectorGrid(s.lon_min, s.lon_max, s.lat_min, s.lat_max, s.cell_deg,
                      s.fl_min, s.fl_max, s.layer_fl)
    before = count_load(traffic, grid)
    after = count_load(traffic.assign(altitude_ft=altitude), grid)
    result = compare(before, after, capacities(before, s.capacity_percentile, s.capacity_factor))
    archive = pd.read_csv(ARCHIVE / "sector_comparison.csv", parse_dates=["hour"])
    archive["hour"] = archive.hour.astype("datetime64[ns]")

    # Splitting intervals at hour boundaries adds occupied hours with no entries.
    # Compare every entry, allowing missing rows only when both counts are zero.
    def entries(table):
        cols = ["baseline_entries", "scenario_entries"]
        counts = table.set_index(["sector_id", "hour"])[cols]
        return counts.loc[counts.ne(0).any(axis=1)].sort_index()

    pd.testing.assert_frame_equal(entries(result.table), entries(archive), check_exact=True)
    assert result.summary["newly_overloaded"] == 16
    assert result.summary["resolved_overloaded"] == 1
    # Three flights reach FL410, outside the half-open study volume.
    assert result.summary["total_occupancy_min_delta"] == -76
