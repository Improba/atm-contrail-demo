"""Tests for the contrail module, on synthetic weather (offline, a few seconds)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from atm_contrail_demo.config import Scenario
from atm_contrail_demo.contrails import (
    CO2_PER_KG_FUEL,
    PER_FLIGHT_COLUMNS,
    PER_WAYPOINT_COLUMNS,
    ContrailResult,
    evaluate,
)
from atm_contrail_demo.met import ISSR_BBOX, synthetic_met
from atm_contrail_demo.traffic import generate_traffic

MAX_AGE = np.timedelta64(3, "h")


def _flight(
    flight_id: str,
    altitude_ft: float,
    *,
    start: str = "2024-01-15 20:00",
    latitude: float = 50.0,
    ground_ends: bool = True,
) -> pd.DataFrame:
    """One-hour eastbound A320 flight along a parallel, crossing ISSR_BBOX at 50N.

    With ``ground_ends`` the first and last waypoints are at altitude 0, like the
    generated traffic.
    """
    n = 61
    alt = np.full(n, altitude_ft)
    if ground_ends:
        alt[0] = alt[-1] = 0.0
    return pd.DataFrame(
        {
            "flight_id": flight_id,
            "time": pd.date_range(start, periods=n, freq="1min"),
            "latitude": np.full(n, latitude),
            "longitude": np.linspace(4.0, 16.0, n),
            "altitude_ft": alt,
            "aircraft_type": "A320",
            "origin": "AAAA",
            "destination": "BBBB",
            "callsign": flight_id.upper(),
        }
    )


@pytest.fixture(scope="module")
def night():
    """Night-time weather (18:00-04:00 UTC) and a batch of hand-made flights."""
    met, rad = synthetic_met("2024-01-15 18:00", hours=11)
    traj = pd.concat(
        [
            _flight("through", 34_000.0),
            _flight("below", 25_000.0),
            _flight("midnight", 34_000.0, start="2024-01-15 23:40"),
        ],
        ignore_index=True,
    )
    return met, rad, traj, evaluate(traj, met, rad, max_age=MAX_AGE)


def test_schema_and_alignment(night):
    _, _, traj, res = night
    assert isinstance(res, ContrailResult)
    assert list(res.per_flight.columns) == PER_FLIGHT_COLUMNS
    assert list(res.per_waypoint.columns) == PER_WAYPOINT_COLUMNS
    assert list(res.per_flight["flight_id"]) == ["through", "below", "midnight"]

    wp = res.per_waypoint
    assert len(wp) == len(traj)
    assert wp.index.equals(traj.index)
    assert (wp["flight_id"].to_numpy() == traj["flight_id"].to_numpy()).all()
    assert (wp["time"].to_numpy() == traj["time"].to_numpy()).all()
    assert np.isfinite(wp["ef_J"]).all()

    # Per-flight EF is the sum of per-waypoint EF.
    sums = wp.groupby("flight_id")["ef_J"].sum()
    pf = res.per_flight.set_index("flight_id")
    np.testing.assert_allclose(pf["contrail_ef_J"], sums.reindex(pf.index), rtol=1e-12)
    np.testing.assert_allclose(pf["co2_kg"], CO2_PER_KG_FUEL * pf["fuel_kg"])


def test_night_flight_through_issr_warms(night):
    _, _, traj, res = night
    pf = res.per_flight.set_index("flight_id")
    assert pf.loc["through", "contrail_ef_J"] > 1e11
    # About 4 deg of longitude at 50N (~290 km) inside the ISSR, +- one grid cell.
    assert 150e3 < pf.loc["through", "contrail_length_m"] < 500e3

    wp = res.per_waypoint[traj["flight_id"] == "through"]
    lon = traj.loc[wp.index, "longitude"]
    warm = wp["ef_J"] > 0
    assert warm.sum() > 5
    # Only waypoints inside the ISSR (one 1-deg grid cell of interpolation slack).
    assert lon[warm].min() >= ISSR_BBOX[0] - 1.0
    assert lon[warm].max() <= ISSR_BBOX[1] + 1.0
    assert (wp.loc[~lon.between(ISSR_BBOX[0] - 1.0, ISSR_BBOX[1] + 1.0), "ef_J"] == 0).all()


def test_flight_below_issr_has_no_contrail(night):
    _, _, _, res = night
    row = res.per_flight.set_index("flight_id").loc["below"]
    assert row["contrail_ef_J"] == 0
    assert row["contrail_length_m"] == 0


def test_fuel_plausible_for_one_hour_a320(night):
    _, _, _, res = night
    fuel = res.per_flight.set_index("flight_id")["fuel_kg"]
    for fid in ("through", "below", "midnight"):
        assert 1500 < fuel[fid] < 3500, (fid, fuel[fid])


def test_flight_across_midnight(night):
    _, _, traj, res = night
    wp = res.per_waypoint[traj["flight_id"] == "midnight"]
    assert wp["time"].dt.date.nunique() == 2
    assert res.per_flight.set_index("flight_id").loc["midnight", "contrail_ef_J"] > 0


def test_flight_outside_met_domain_gives_zeros(night):
    met, rad, _, _ = night
    traj = pd.concat(
        [
            _flight("inside", 34_000.0),
            _flight("far_north", 34_000.0, latitude=75.0),  # outside the grid
            _flight("next_day", 34_000.0, start="2024-01-17 12:00"),  # outside in time
        ],
        ignore_index=True,
    )
    with pytest.warns(UserWarning, match="outside the weather domain"):
        res = evaluate(traj, met, rad, max_age=MAX_AGE)
    pf = res.per_flight.set_index("flight_id")
    for fid in ("far_north", "next_day"):
        assert (pf.loc[fid] == 0).all()
    assert pf.loc["inside", "fuel_kg"] > 0
    assert len(res.per_waypoint) == len(traj)

    # Nothing evaluable at all: zeros, no exception.
    with pytest.warns(UserWarning):
        res = evaluate(traj[traj["flight_id"] != "inside"], met, rad, max_age=MAX_AGE)
    assert (res.per_flight[["fuel_kg", "contrail_ef_J"]] == 0).all().all()


def test_daytime_contrail_cools():
    met, rad = synthetic_met("2024-01-15 08:00", hours=8)
    res = evaluate(_flight("day", 34_000.0, start="2024-01-15 10:00"), met, rad, max_age=MAX_AGE)
    assert res.per_flight.loc[0, "contrail_ef_J"] < 0
    assert res.per_flight.loc[0, "contrail_length_m"] > 0


def test_fuel_includes_low_altitude_segments(night, monkeypatch):
    from pycontrails.models.cocip import Cocip

    met, rad, _, _ = night
    traj = _flight("climb", 34_000.0)
    traj.loc[:17, "altitude_ft"] = np.arange(18) * 2_000.0
    traj.loc[43:, "altitude_ft"] = np.arange(17, -1, -1) * 2_000.0
    original = Cocip.eval
    flows = []

    def record(model, fleet):
        result = original(model, fleet)
        flows.extend(result.dataframe["fuel_flow"].iloc[:-1])
        return result

    monkeypatch.setattr(Cocip, "eval", record)
    result = evaluate(traj, met, rad, max_age=MAX_AGE, strict=True)
    assert len(flows) == 60 and np.all(np.asarray(flows) > 0)
    assert result.per_flight.loc[0, "fuel_kg"] == pytest.approx(60 * sum(flows))


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -1.0])
def test_invalid_fuel_flow_cannot_silently_reduce_burn(night, monkeypatch, invalid):
    from pycontrails.models.cocip import Cocip

    met, rad, _, _ = night
    traj = _flight("broken", 34_000.0)
    data = traj.assign(fuel_flow=1.0)
    data.loc[30, "fuel_flow"] = invalid
    monkeypatch.setattr(Cocip, "eval", lambda self, fleet: SimpleNamespace(dataframe=data))
    with pytest.raises(ValueError, match="Invalid PS fuel flow on 1 flight segment"):
        evaluate(traj, met, rad, max_age=MAX_AGE, strict=True)


def test_strict_rejects_partial_and_above_grid_flights(night):
    met, rad, _, _ = night
    for column, value in (("longitude", -1.0), ("altitude_ft", 46_000.0)):
        traj = _flight("partial", 34_000.0)
        traj.loc[30, column] = value
        with pytest.raises(ValueError, match="outside the weather domain"):
            evaluate(traj, met, rad, max_age=MAX_AGE, strict=True)


def test_duplicate_time_is_not_a_valid_segment(night):
    met, rad, _, _ = night
    traj = _flight("duplicate", 34_000.0)
    traj.loc[1, "time"] = traj.time.iloc[0]
    with pytest.raises(ValueError, match="unique"):
        evaluate(traj, met, rad, max_age=MAX_AGE)


def test_mixed_generated_traffic():
    scenario = Scenario(n_flights=40, seed=3, lon_min=4.0, lon_max=16.0, lat_min=46.0, lat_max=54.0)
    traj = generate_traffic(scenario)
    # Keep the generated row order but shuffle the index labels to check alignment.
    traj.index = np.random.default_rng(0).permutation(len(traj)) + 1000
    met, rad = synthetic_met(
        scenario.start - pd.Timedelta(hours=1), hours=32,
        longitudes=np.arange(-15., 24.), latitudes=np.arange(33., 67.),
    )
    res = evaluate(traj, met, rad, max_age=MAX_AGE, strict=True)

    n_flights = traj["flight_id"].nunique()
    assert len(res.per_flight) == n_flights
    assert res.per_waypoint.index.equals(traj.index)
    assert (res.per_flight["fuel_kg"] > 0).all()
    assert np.isfinite(res.per_flight.drop(columns="flight_id").to_numpy()).all()
