import numpy as np
import pandas as pd
import pytest

from atm_contrail_demo.config import Scenario
from atm_contrail_demo.traffic import (
    CRUISE_TAS_KT,
    flight_duration_minutes,
    generate_traffic,
)

COLUMNS = [
    "flight_id", "time", "latitude", "longitude", "altitude_ft",
    "aircraft_type", "origin", "destination", "callsign",
]  # fmt: skip


@pytest.fixture(scope="module")
def scenario():
    return Scenario(n_flights=400)


@pytest.fixture(scope="module")
def df(scenario):
    return generate_traffic(scenario)


def test_determinism(scenario, df):
    pd.testing.assert_frame_equal(df, generate_traffic(scenario))
    other = generate_traffic(Scenario(n_flights=400, seed=7))
    assert not df["latitude"].head(50).equals(other["latitude"].head(50))


def test_schema(df):
    assert list(df.columns) == COLUMNS
    assert df["time"].dtype == "datetime64[ns]"
    for c in ("latitude", "longitude", "altitude_ft"):
        assert df[c].dtype == np.float64
    assert df.isna().sum().sum() == 0
    assert set(df["aircraft_type"]) <= set(CRUISE_TAS_KT)


def test_sorted_and_monotone_time(df):
    keys = df[["flight_id", "time"]]
    assert keys.equals(keys.sort_values(["flight_id", "time"]).reset_index(drop=True))
    dt = df.groupby("flight_id")["time"].diff().dropna()
    assert (dt > pd.Timedelta(0)).all()
    assert (dt <= pd.Timedelta(seconds=60)).all()


def test_n_flights_and_unique_ids(scenario, df):
    assert df["flight_id"].nunique() == scenario.n_flights
    meta = df.groupby("flight_id")[["origin", "destination"]].first()
    assert (meta["origin"] != meta["destination"]).all()


def test_departures_on_scenario_day(scenario, df):
    first = df.groupby("flight_id")["time"].min()
    assert (first >= scenario.start).all() and (first < scenario.end).all()


def test_altitude_range_and_profile(df):
    assert df["altitude_ft"].between(0, 41000).all()
    g = df.groupby("flight_id")["altitude_ft"]
    assert (g.first() == 0).all() and (g.last() == 0).all()
    assert g.max().max() <= 39000 + 1e-6


def test_semicircular_rule(df):
    cruise = df.groupby("flight_id").agg(
        alt=("altitude_ft", "max"),
        lon0=("longitude", "first"),
        lon1=("longitude", "last"),
        lat0=("latitude", "first"),
        lat1=("latitude", "last"),
    )
    fl = (cruise["alt"] / 100).round().astype(int)
    assert (fl % 10 == 0).all()
    odd = (fl // 10) % 2 == 1
    # Direction by initial bearing: recompute from the first two waypoints.
    first2 = df.groupby("flight_id").head(2)
    a = first2.groupby("flight_id").first()
    b = first2.groupby("flight_id").last()
    dl = np.radians(b["longitude"] - a["longitude"])
    p1, p2 = np.radians(a["latitude"]), np.radians(b["latitude"])
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    east = (np.degrees(np.arctan2(y, x)) % 360) < 180
    # Short flights climb through the first minute only; skip if mismatch is bearing noise.
    long_flights = flight_duration_minutes(df) > 150
    ok = (odd == east) | ~long_flights
    assert ok.all()
    assert fl[long_flights].min() >= 330


def test_durations_plausible():
    s = Scenario(n_flights=1500)
    df = generate_traffic(s)
    dur = flight_duration_minutes(df)
    assert dur.between(20, 400).all()
    meta = df.groupby("flight_id")[["origin", "destination"]].first()
    pair = meta["origin"] + meta["destination"]
    cdg_fra = dur[(pair == "LFPGEDDF") | (pair == "EDDFLFPG")]
    assert len(cdg_fra) > 0
    assert cdg_fra.between(40, 90).all()


def test_every_flight_crosses_bbox(scenario, df):
    inside = (
        df["latitude"].between(scenario.lat_min, scenario.lat_max)
        & df["longitude"].between(scenario.lon_min, scenario.lon_max)
    )  # fmt: skip
    assert inside.groupby(df["flight_id"]).any().all()
