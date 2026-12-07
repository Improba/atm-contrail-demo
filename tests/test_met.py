"""Tests for the weather module (synthetic weather offline, ERA5 behind the network mark)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest
from pycontrails import Flight
from pycontrails.models.cocip import Cocip
from pycontrails.models.ps_model import PSFlight
from pycontrails.physics import thermo

from atm_contrail_demo.met import (
    DRY_RHI,
    ISSR_BBOX,
    ISSR_LEVEL_HPA,
    ISSR_PRESSURE_RANGE_HPA,
    ISSR_RHI,
    MET_VARIABLES,
    RAD_VARIABLES,
    default_humidity_scaling,
    load_era5,
    synthetic_met,
)

DIMS = ("longitude", "latitude", "level", "time")


@pytest.fixture(scope="module")
def synthetic():
    return synthetic_met()


def _rhi(met, lon, lat, level):
    point = met.data.sel(longitude=lon, latitude=lat, level=level).isel(time=0)
    return float(
        thermo.rhi(
            point["specific_humidity"].values,
            point["air_temperature"].values,
            level * 100.0,
        )
    )


def test_synthetic_has_cocip_variables(synthetic):
    met, rad = synthetic
    for name in MET_VARIABLES:
        assert met.data[name].dims == DIMS
        assert np.isfinite(met.data[name].values).all()
    for name in RAD_VARIABLES:
        assert rad.data[name].dims == DIMS
    assert list(rad.data["level"].values) == [-1.0]
    assert met.data.sizes["time"] == rad.data.sizes["time"] >= 2

    # pycontrails' own checks: raises if anything Cocip needs is missing.
    met.ensure_vars(Cocip.met_variables)
    rad.ensure_vars(Cocip.rad_variables)


def test_synthetic_issr_located_where_expected(synthetic):
    met, _ = synthetic
    lon_min, lon_max, lat_min, lat_max = ISSR_BBOX
    centre = ((lon_min + lon_max) / 2, (lat_min + lat_max) / 2)

    for level in ISSR_PRESSURE_RANGE_HPA:
        assert _rhi(met, *centre, level) == pytest.approx(ISSR_RHI, rel=1e-3)
    assert _rhi(met, *centre, ISSR_LEVEL_HPA) > 1.0

    # Dry outside the box horizontally and vertically.
    assert _rhi(met, lon_min - 3, centre[1], ISSR_LEVEL_HPA) == pytest.approx(DRY_RHI, rel=1e-3)
    assert _rhi(met, centre[0], lat_max + 3, ISSR_LEVEL_HPA) == pytest.approx(DRY_RHI, rel=1e-3)
    assert _rhi(met, *centre, 400.0) == pytest.approx(DRY_RHI, rel=1e-3)

    # Cold enough at cruise levels for contrail formation.
    t_250 = float(met.data["air_temperature"].sel(level=250.0).max())
    assert t_250 < 225.0


def _flight(flight_id: str, altitude_ft: float, latitude: float = 50.0) -> Flight:
    """One-hour eastbound flight along a parallel, crossing ISSR_BBOX at 50N."""
    n = 61
    df = pd.DataFrame(
        {
            "longitude": np.linspace(4.0, 16.0, n),
            "latitude": np.full(n, latitude),
            "altitude_ft": np.full(n, altitude_ft),
            "time": pd.date_range("2024-01-15 10:00", periods=n, freq="1min"),
        }
    )
    return Flight(df, flight_id=flight_id, aircraft_type="A320")


def test_cocip_runs_on_synthetic_weather(synthetic):
    met, rad = synthetic
    flights = [
        _flight("through_issr", 34_000.0),
        _flight("below_issr", 25_000.0),
        _flight("north_of_issr", 34_000.0, latitude=56.0),
    ]

    tic = time.perf_counter()
    cocip = Cocip(
        met,
        rad,
        humidity_scaling=default_humidity_scaling(),
        aircraft_performance=PSFlight(),
        max_age=np.timedelta64(3, "h"),
    )
    out = {f.attrs["flight_id"]: f.dataframe for f in cocip.eval(flights)}
    assert time.perf_counter() - tic < 10.0

    through = out["through_issr"]
    assert (through["fuel_flow"].iloc[:-1] > 0).all()  # last waypoint has no segment
    assert through["contrail_age"].max() > pd.Timedelta(0)
    assert np.abs(np.nansum(through["ef"])) > 0
    # Persistent contrails only form where the flight is inside the ISSR box.
    formed = through.loc[through["contrail_age"] > pd.Timedelta(0), "longitude"]
    assert formed.min() >= ISSR_BBOX[0] - 1.0
    assert formed.max() <= ISSR_BBOX[1] + 1.0

    for name in ("below_issr", "north_of_issr"):
        assert np.nansum(out[name]["ef"]) == 0.0
        assert out[name]["contrail_age"].max() == pd.Timedelta(0)

    assert set(cocip.contrail["flight_id"]) == {"through_issr"}


@pytest.mark.network
def test_load_era5_small_box(tmp_path):
    start = pd.Timestamp("2024-01-15 12:00")
    bbox = (0.0, 4.0, 46.0, 50.0)
    kwargs = {
        "pressure_levels": (200.0, 250.0, 300.0),
        "margin_deg": 1.0,
        "pad_before": pd.Timedelta(0),
        "pad_after": pd.Timedelta(hours=1),
    }

    met, rad = load_era5(start, start, bbox, tmp_path, **kwargs)

    assert met.data.sizes["time"] == rad.data.sizes["time"] == 2
    assert list(met.data["level"].values) == [200.0, 250.0, 300.0]
    assert float(met.data["longitude"].min()) == pytest.approx(-1.0)
    assert float(met.data["latitude"].max()) == pytest.approx(51.0)
    met.ensure_vars(Cocip.met_variables)
    rad.ensure_vars(Cocip.rad_variables)
    t = met.data["air_temperature"].values
    assert np.isfinite(t).all() and 190.0 < t.min() and t.max() < 250.0

    # Second call is served from the NetCDF cache.
    tic = time.perf_counter()
    load_era5(start, start, bbox, tmp_path, **kwargs)
    assert time.perf_counter() - tic < 5.0

    Cocip(met, rad, humidity_scaling=default_humidity_scaling())
