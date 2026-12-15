"""Tests for sector counting (C++ kernel and NumPy reference), capacities, overloads."""

import numpy as np
import pandas as pd
import pytest

from atm_contrail_demo import sectors
from atm_contrail_demo.sectors import SectorGrid, capacities, compare, count_load

BACKENDS = ["numpy"] + (["cpp"] if sectors.cpp_available() else [])
T0 = pd.Timestamp("2024-01-15 00:00")

# 10 x 10 degree volume, 1-degree cells, one layer FL300-FL400 plus one FL400-FL500.
GRID = SectorGrid(0, 10, 40, 50, cell_deg=1.0, fl_min=300, fl_max=500, layer_fl=100)


def make_traj(flights):
    """flights: {id: [(minute, lon, lat, alt_ft), ...]} -> trajectory DataFrame."""
    rows = [
        (fid, T0 + pd.Timedelta(minutes=m), lat, lon, alt)
        for fid, wps in flights.items()
        for m, lon, lat, alt in wps
    ]
    return pd.DataFrame(rows, columns=["flight_id", "time", "latitude", "longitude", "altitude_ft"])


def sid(lon, lat, alt=35000):
    return int(GRID.sector_ids([lon], [lat], [alt])[0])


def get(df, sector, minute_of_day):
    hour = T0 + pd.Timedelta(minutes=minute_of_day)
    row = df[(df.sector_id == sector) & (df.hour == hour)]
    return None if row.empty else row.iloc[0]


def test_sector_ids_and_describe():
    assert sid(0.5, 40.5) == 0
    assert sid(1.5, 40.5) == 1
    assert sid(0.5, 41.5) == 10
    assert sid(0.5, 40.5, 45000) == 100  # second layer
    assert sid(0.5, 40.5, 29000) == -1  # below the band
    assert sid(0.5, 40.5, 50000) == -1  # at/above the top
    assert sid(10.0, 40.5) == -1 and sid(-0.1, 40.5) == -1
    d = GRID.describe()
    assert len(d) == GRID.n_sectors == 200
    r = d.iloc[101]
    assert (r.lon_min, r.lat_min, r.fl_min, r.fl_max) == (1.0, 40.0, 400.0, 500.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_enter_exit_reenter(backend):
    # A -> B -> A: three entries, A counted twice; one waypoint per minute.
    a, b = (0.5, 40.5), (1.5, 40.5)
    traj = make_traj({"F1": [(0, *a, 35000), (1, *a, 35000), (2, *b, 35000), (3, *a, 35000), (4, *a, 35000)]})
    out = count_load(traj, GRID, backend=backend)
    ra, rb = get(out, sid(*a), 0), get(out, sid(*b), 0)
    assert ra.entries == 2 and rb.entries == 1
    # Sector A: 0->1, 1->2 and 3->4 (the last waypoint has no following interval).
    assert ra.occupancy_min == pytest.approx(3)
    assert rb.occupancy_min == pytest.approx(1)  # 2->3


@pytest.mark.parametrize("backend", BACKENDS)
def test_start_inside_counts_as_entry_and_two_flights(backend):
    p = (0.5, 40.5)
    traj = make_traj({
        "F1": [(10, *p, 35000), (11, *p, 35000)],
        "F2": [(20, *p, 35000), (21, *p, 35000), (22, *p, 35000)],
    })
    out = count_load(traj, GRID, backend=backend)
    r = get(out, sid(*p), 0)
    assert r.entries == 2
    assert r.occupancy_min == pytest.approx(1 + 2)


@pytest.mark.parametrize("backend", BACKENDS)
def test_crossing_bins(backend):
    a, b = (0.5, 40.5), (1.5, 40.5)
    traj = make_traj({"F1": [(58, *a, 35000), (59, *a, 35000), (60, *b, 35000), (61, *b, 35000)]})
    out = count_load(traj, GRID, backend=backend)
    assert get(out, sid(*a), 0).entries == 1
    assert get(out, sid(*b), 0) is None
    assert get(out, sid(*b), 60).entries == 1
    assert set(out.hour) == {T0, T0 + pd.Timedelta(hours=1)}


@pytest.mark.parametrize("backend", BACKENDS)
def test_split_occupancy_across_midnight_and_sector_change(backend):
    a, b = (0.5, 40.5), (1.5, 40.5)
    traj = make_traj({"F1": [(1439.5, *a, 35000), (1440.5, *b, 35000), (1441, *b, 35000)]})
    out = count_load(traj, GRID, backend=backend)
    assert get(out, sid(*a), 1380).entries == 1
    assert get(out, sid(*a), 1440).entries == 0
    assert get(out, sid(*b), 1440).entries == 1
    np.testing.assert_allclose(out.occupancy_min, [0.5, 0.5, 0.5])


@pytest.mark.parametrize("backend", BACKENDS)
def test_split_over_many_bins_stops_on_exact_boundary(backend):
    traj = make_traj({"F1": [(14, 0.5, 40.5, 35000), (60, 0.5, 40.5, 20000)]})
    out = count_load(traj, GRID, bin_minutes=15, backend=backend)
    assert out.entries.tolist() == [1, 0, 0, 0]
    np.testing.assert_allclose(out.occupancy_min, [1, 15, 15, 15])
    assert out.occupancy_min.sum() == pytest.approx(46)


@pytest.mark.parametrize("backend", BACKENDS)
def test_invalid_times_and_bins(backend):
    traj = make_traj({"F1": [(2, 0.5, 40.5, 35000), (3, 0.5, 40.5, 35000)]})
    for width in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="bin_minutes"):
            count_load(traj, GRID, width, backend=backend)
    for time in (T0, traj.time.iloc[0], pd.NaT):
        traj.loc[1, "time"] = time
        with pytest.raises(ValueError, match="strictly increasing"):
            count_load(traj, GRID, backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_vertical_band_and_outside(backend):
    p = (0.5, 40.5)
    traj = make_traj({
        # Climbs out of the band (FL290), returns later: entering again is a new entry.
        "F1": [(0, *p, 31000), (1, *p, 29000), (2, *p, 29000), (3, *p, 31000)],
        # Entirely outside horizontally.
        "F2": [(0, 20.0, 40.5, 35000), (1, 21.0, 40.5, 35000)],
        # Changes layer: FL350 -> FL410.
        "F3": [(0, *p, 35000), (1, *p, 41000)],
    })
    out = count_load(traj, GRID, backend=backend)
    low = get(out, sid(*p, 35000), 0)
    high = get(out, sid(*p, 41000), 0)
    assert low.entries == 3  # F1 twice, F3 once
    assert high.entries == 1
    assert out.entries.sum() == 4
    assert low.occupancy_min == pytest.approx(1 + 0 + 1)  # F1: 0->1 (inside) and 3 (no next); F3: 0->1
    assert high.occupancy_min == 0.0  # last waypoint of F3: no following interval


def test_empty_and_unsorted():
    empty = make_traj({"F1": [(0, 20.0, 40.5, 35000), (1, 21.0, 40.5, 35000)]})
    for backend in BACKENDS:
        out = count_load(empty, GRID, backend=backend)
        assert list(out.columns) == ["sector_id", "hour", "entries", "occupancy_min"] and out.empty
    bad = make_traj({"A": [(0, 1, 41, 35000)], "B": [(0, 1, 41, 35000)]})
    bad = pd.concat([bad, bad.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError):
        count_load(bad, GRID, backend="numpy")


def random_traj(n_flights, n_wp, seed=0):
    rng = np.random.default_rng(seed)
    fid = np.repeat([f"F{i:06d}" for i in range(n_flights)], n_wp)
    start = rng.uniform(0, 20 * 60, n_flights)
    minutes = (start[:, None] + np.arange(n_wp)[None, :] * rng.choice([1.0, 1.0, 0.5], (n_flights, 1)))
    lon0, lat0 = rng.uniform(-2, 12, n_flights), rng.uniform(38, 52, n_flights)
    ang = rng.uniform(0, 2 * np.pi, n_flights)
    step = 0.05
    k = np.arange(n_wp)[None, :]
    lon = lon0[:, None] + np.cos(ang)[:, None] * step * k
    lat = lat0[:, None] + np.sin(ang)[:, None] * step * k
    alt = rng.choice([28000.0, 31000.0, 35000.0, 41000.0, 52000.0], (n_flights, 1)) + rng.normal(0, 800, (n_flights, n_wp))
    return pd.DataFrame({
        "flight_id": fid,
        "time": T0 + pd.to_timedelta(minutes.ravel(), unit="min").round("s"),
        "latitude": lat.ravel(), "longitude": lon.ravel(), "altitude_ft": alt.ravel(),
    })


@pytest.mark.skipif(not sectors.cpp_available(), reason="C++ extension not built")
@pytest.mark.parametrize("bin_minutes", [60, 15])
def test_cpp_equals_numpy_on_random_data(bin_minutes):
    traj = random_traj(3000, 40, seed=1)
    a = count_load(traj, GRID, bin_minutes, backend="cpp")
    b = count_load(traj, GRID, bin_minutes, backend="numpy")
    assert len(a) > 1000
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9)
    assert (a.entries.to_numpy() == b.entries.to_numpy()).all()
    assert a.entries.sum() > 0 and a.occupancy_min.sum() > 0


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("width", [60, 15, 2.5])
def test_irregular_intervals_conserve_in_grid_time(backend, width):
    # Across midnight, then outside for 2.5 minutes, then back in the same sector.
    p = (0.5, 40.5, 35000)
    traj = make_traj({
        "A": [(1439.25, *p), (1444.5, *p), (1445, 0.5, 40.5, 29000),
              (1447.5, *p), (1510.25, *p)],
        "B": [(1440, *p), (1440.5, *p)],
    })
    counts = count_load(traj, GRID, bin_minutes=width, backend=backend)
    assert counts.entries.sum() == 3
    assert counts.occupancy_min.sum() == pytest.approx(5.75 + 62.75 + 0.5)
    assert counts.iloc[0].occupancy_min == pytest.approx(0.75)


def test_auto_backend_runs():
    traj = make_traj({"F1": [(0, 0.5, 40.5, 35000), (1, 0.5, 40.5, 35000)]})
    assert count_load(traj, GRID).entries.sum() == 1
    with pytest.raises(ValueError):
        count_load(traj, GRID, backend="fortran")


def counts(rows):
    return pd.DataFrame(rows, columns=["sector_id", "hour", "entries", "occupancy_min"])


def test_capacities():
    h = [T0 + pd.Timedelta(hours=i) for i in range(20)]
    # Sector 1: entries 1..20 -> P95 = 19.05; x1.1 = 20.955 -> 21.
    rows = [(1, h[i], i + 1, 0.0) for i in range(20)]
    # Sector 2: single bin with 0 entries -> capacity floor of 1.
    rows += [(2, h[0], 0, 5.0)]
    # Sector 3: constant 10 -> 10 * 1.1 must give 11, not 12 (float noise).
    rows += [(3, h[i], 10, 0.0) for i in range(5)]
    cap = capacities(counts(rows))
    assert cap[1] == 21 and cap[2] == 1 and cap[3] == 11
    assert capacities(counts(rows), percentile=100, factor=1.0)[1] == 20


def test_compare_and_newly_overloaded():
    h0, h1 = T0, T0 + pd.Timedelta(hours=1)
    base = counts([(1, h0, 5, 0), (1, h1, 12, 0), (2, h0, 4, 0)])
    scen = counts([(1, h0, 9, 0), (1, h1, 8, 0), (2, h0, 4, 0), (3, h1, 3, 0)])
    cap = pd.Series({1: 10, 2: 4})  # sector 3 unknown -> default capacity 1
    res = compare(base, scen, cap)
    s = res.summary
    assert s["n_overloaded_sector_hours_baseline"] == 1  # (1,h1): 12 > 10
    assert s["n_overloaded_sector_hours_scenario"] == 1  # (3,h1): 3 > 1
    assert s["newly_overloaded"] == 1 and s["resolved_overloaded"] == 1
    assert s["max_excess_baseline"] == 2 and s["max_excess_scenario"] == 2
    assert s["total_entries_delta"] == (9 + 8 + 4 + 3) - (5 + 12 + 4) == 3
    t = res.table.set_index(["sector_id", "hour"])
    assert t.loc[(1, h1), "baseline_overload"] and not t.loc[(1, h1), "scenario_overload"]
    assert t.loc[(3, h1), "newly_overloaded"] and t.loc[(3, h1), "baseline_entries"] == 0
    assert not t.loc[(2, h0), "scenario_overload"]  # entries == capacity is not overload


def test_at_grid_ceiling_time_leaves_the_study_volume():
    grid = SectorGrid(0, 10, 40, 50, fl_min=250, fl_max=410, layer_fl=40)
    traj = make_traj({"F1": [(0, 0.5, 40.5, 39000), (1, 0.5, 40.5, 39000),
                             (3, 0.5, 40.5, 39000)]})
    before = count_load(traj, grid)
    traj.loc[1, "altitude_ft"] = 41000
    after = count_load(traj, grid)
    s = compare(before, after, capacities(before)).summary
    assert s["total_occupancy_min_baseline"] == 3
    assert s["total_occupancy_min_scenario"] == 1
    assert s["total_occupancy_min_delta"] == -2
