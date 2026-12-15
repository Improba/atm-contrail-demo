"""Fuel burn and contrail climate impact of each flight, computed with CoCiP.

Background for the non-specialist
---------------------------------
Aircraft engines emit water vapour and soot. When the air at cruise level is cold
and humid enough (the *Schmidt-Appleman criterion*), this exhaust condenses into a
line-shaped ice cloud: a **contrail**. Most contrails vanish within a minute. They
only *persist* - sometimes for many hours, spreading into cirrus-like clouds - when
the flight crosses an **ice-supersaturated region** (ISSR): a layer of air that holds
more water vapour than it would at equilibrium with ice. ISSRs are typically a few
hundred metres thick and a few hundred kilometres wide, so a small change of flight
level is often enough to avoid them.

A persistent contrail changes the Earth's energy balance in two opposite ways:

- by day it reflects sunlight back to space (cooling);
- day and night it traps infrared radiation emitted by the surface (warming).

Night-time contrails therefore always warm, and on average contrails warm the
climate - by an amount comparable to that of aviation's CO2 according to current
estimates, with a large uncertainty.

**CoCiP** (Contrail Cirrus Prediction model, Schumann 2012), as implemented in the
open-source `pycontrails <https://py.contrails.org>`_ library, follows each contrail
segment formed along a trajectory: it checks the formation criterion, simulates the
initial sinking of the wake, then advects the contrail with the wind and evolves its
width, depth and ice crystals in time-step until it sublimates (or reaches
``max_age``). At every step it computes the contrail's radiative forcing from the
weather data and the top-of-atmosphere radiation.

**Energy forcing** (EF, in joules) is the radiative forcing of a contrail integrated
over its area and its whole lifetime. It is the standard per-flight metric for
contrail avoidance: positive EF means the contrail warms the climate, negative
means it cools. As an order of magnitude, a warming contrail of a few hundred km
reaches 1e12-1e14 J; burning 1 kg of fuel emits 3.16 kg of CO2.

Fuel flow along the trajectory is computed by pycontrails' Poll-Schumann (PS)
aircraft performance model (:class:`~pycontrails.models.ps_model.PSFlight`), which
CoCiP also needs for the exhaust properties.

What this module does
---------------------
:func:`evaluate` takes the trajectory table (see ``docs/PLAN.md``), runs PSFlight and
CoCiP on all flights in a **single** CoCiP evaluation (pycontrails' ``Fleet`` mode,
much faster than flight by flight), and returns a :class:`ContrailResult` with one
row per flight and one row per input waypoint.

Implementation choices
----------------------
- The trajectory is passed to CoCiP as is: no resampling. CoCiP keeps every input
  waypoint (it only filters internally which waypoints form contrails), and results
  are mapped back on ``(flight_id, waypoint index)``; waypoints with no result get 0.
- Flights that do not touch the weather domain at all, and flights whose aircraft
  type is not covered by the PS model, are skipped with a warning and get zeros.
- ``fuel_kg`` integrates PS fuel flow [kg/s] over each segment. Below the weather
  grid, PS uses standard-atmosphere temperature and ground speed as airspeed.
  The last waypoint of each flight has no segment.
- ``contrail_length_m`` is the total length of the flight segments that formed a
  *persistent* contrail, i.e. waypoints whose CoCiP ``contrail_age`` is positive.
  The segment length is CoCiP's own ``segment_length`` column (great-circle length
  from the waypoint to the next one, in metres).
- ``ef_J`` on a waypoint is the lifetime energy forcing of the contrail segment that
  started at that waypoint (CoCiP's ``ef`` column). ``contrail_ef_J`` is its sum over
  the flight.
"""

from __future__ import annotations

import logging
import time as _time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pycontrails import Fleet, MetDataset
from pycontrails.models.cocip import Cocip
from pycontrails.models.ps_model import PSFlight
from pycontrails.physics import units

from .met import default_humidity_scaling

logger = logging.getLogger(__name__)

#: kg of CO2 emitted per kg of jet fuel burnt.
CO2_PER_KG_FUEL = 3.16

PER_FLIGHT_COLUMNS = ["flight_id", "fuel_kg", "co2_kg", "contrail_ef_J", "contrail_length_m"]
PER_WAYPOINT_COLUMNS = ["flight_id", "time", "ef_J"]


@dataclass
class ContrailResult:
    """Output of :func:`evaluate`.

    Attributes
    ----------
    per_flight
        One row per input flight (in order of first appearance):
        ``flight_id, fuel_kg, co2_kg, contrail_ef_J, contrail_length_m``. A flight
        without contrails still has fuel and CO2. Skipped flights have all zeros.
    per_waypoint
        One row per input waypoint, with the same index and row order as the input
        trajectory table: ``flight_id, time, ef_J``. ``ef_J`` is 0 where no
        persistent contrail formed.
    """

    per_flight: pd.DataFrame
    per_waypoint: pd.DataFrame


def evaluate(
    traj: pd.DataFrame,
    met: MetDataset,
    rad: MetDataset,
    *,
    max_age: np.timedelta64 = np.timedelta64(12, "h"),
    humidity_scaling: Any = "default",
    progress: bool = False,
    strict: bool = False,
) -> ContrailResult:
    """Compute fuel burn and contrail energy forcing for every flight of ``traj``.

    Parameters
    ----------
    traj
        Trajectory table (``flight_id, time, latitude, longitude, altitude_ft,
        aircraft_type``; other columns are ignored). Times must be naive UTC and
        strictly increasing within each flight.
    met, rad
        Weather, as returned by :func:`atm_contrail_demo.met.load_era5` or
        :func:`atm_contrail_demo.met.synthetic_met`.
    max_age
        Maximum contrail lifetime followed by CoCiP. Keep it consistent with the
        time padding of the weather data (12 h by default in :mod:`.met`).
    humidity_scaling
        ``"default"`` uses :func:`atm_contrail_demo.met.default_humidity_scaling`
        (identity for the synthetic field). ``None`` disables it. Any pycontrails
        ``HumidityScaling`` instance is used as is.
    progress
        Log progress and timing at INFO level.
    strict
        Reject skipped flights and incomplete weather coverage. The pipeline
        uses this for both the baseline and every avoidance option.

    Returns
    -------
    ContrailResult
    """
    tic = _time.perf_counter()
    log = logger.info if progress else logger.debug

    missing = {"flight_id", "time", "latitude", "longitude", "altitude_ft", "aircraft_type"}
    missing -= set(traj.columns)
    if missing:
        raise ValueError(f"trajectory table is missing columns: {sorted(missing)}")

    if isinstance(humidity_scaling, str):
        if humidity_scaling != "default":
            raise ValueError(f"unknown humidity_scaling {humidity_scaling!r}")
        humidity_scaling = default_humidity_scaling(met)

    # Work on a copy with a positional index and an explicit per-flight waypoint index.
    df = pd.DataFrame(
        {
            "flight_id": traj["flight_id"].astype(str).to_numpy(),
            "time": pd.to_datetime(traj["time"]).to_numpy(dtype="datetime64[ns]"),
            "longitude": traj["longitude"].to_numpy(dtype=float),
            "latitude": traj["latitude"].to_numpy(dtype=float),
            "altitude_ft": traj["altitude_ft"].to_numpy(dtype=float),
            "aircraft_type": traj["aircraft_type"].astype(str).to_numpy(),
        }
    )
    df["_row"] = np.arange(len(df))
    # Fleet mode needs contiguous blocks per flight, sorted by time.
    df = df.sort_values(["flight_id", "time"], kind="stable")
    if df["time"].isna().any() or df.duplicated(["flight_id", "time"]).any():
        raise ValueError("Flight timestamps must be present and unique within each flight")
    df["waypoint"] = df.groupby("flight_id", sort=False).cumcount()
    flight_ids = pd.unique(traj["flight_id"].astype(str))

    usable = _usable_flights(df, met, strict=strict)
    log("CoCiP: %d flights, %d evaluated", len(flight_ids), usable.sum())

    # Per-waypoint outputs, positional on `df`'s current order; zeros by default.
    n = len(df)
    ef = np.zeros(n)
    fuel_seg = np.zeros(n)
    length_seg = np.zeros(n)

    sub = df[df["flight_id"].map(usable).to_numpy()]
    if len(sub):
        out = _run_cocip(sub, met, rad, humidity_scaling=humidity_scaling, max_age=max_age)
        # Map back on (flight_id, waypoint).
        key = pd.MultiIndex.from_arrays([df["flight_id"], df["waypoint"]])
        pos = key.get_indexer(pd.MultiIndex.from_arrays([out["flight_id"], out["waypoint"]]))
        if (pos < 0).any() or len(pos) != len(sub) or not pd.Index(pos).is_unique:
            raise ValueError("CoCiP output does not match the evaluated waypoints")
        # CoCiP uses NaN for non-forming waypoints. Infinite forcing is invalid.
        ef[pos] = out["ef"].fillna(0.0).to_numpy(dtype=float)
        if not np.isfinite(ef).all():
            raise ValueError("Invalid contrail energy forcing")
        fuel_seg[pos] = out["fuel_kg_segment"].to_numpy()
        length_seg[pos] = out["contrail_length_segment"].to_numpy()

    df["ef_J"] = ef
    df["fuel_kg"] = fuel_seg
    df["contrail_length_m"] = length_seg

    grouped = df.groupby("flight_id", sort=False)[["fuel_kg", "ef_J", "contrail_length_m"]].sum()
    per_flight = grouped.reindex(flight_ids).fillna(0.0).reset_index()
    per_flight = per_flight.rename(columns={"index": "flight_id", "ef_J": "contrail_ef_J"})
    per_flight["co2_kg"] = CO2_PER_KG_FUEL * per_flight["fuel_kg"]
    per_flight = per_flight[PER_FLIGHT_COLUMNS]

    df = df.sort_values("_row")
    per_waypoint = pd.DataFrame(
        {
            "flight_id": traj["flight_id"].to_numpy(),
            "time": traj["time"].to_numpy(),
            "ef_J": df["ef_J"].to_numpy(),
        },
        index=traj.index,
    )

    log(
        "CoCiP done in %.1f s (%d flights with persistent contrails)",
        _time.perf_counter() - tic,
        int((per_flight["contrail_length_m"] > 0).sum()),
    )
    return ContrailResult(per_flight=per_flight, per_waypoint=per_waypoint)


def _usable_flights(df: pd.DataFrame, met: MetDataset, *, strict: bool) -> pd.Series:
    """Flights that CoCiP can evaluate: >= 2 waypoints, PS-supported type, inside met.

    Returns a boolean Series indexed by flight_id; warns about the others.
    """
    ps = PSFlight()
    first = df.groupby("flight_id", sort=False).agg(
        aircraft_type=("aircraft_type", "first"), n=("time", "size")
    )
    types = first["aircraft_type"].unique()
    supported = {t: ps.check_aircraft_type_availability(t, raise_error=False) for t in types}
    type_ok = first["aircraft_type"].map(supported).astype(bool)
    long_enough = first["n"] >= 2

    # Horizontal and temporal overlap with the weather domain (any waypoint inside).
    coords = met.data
    t = df["time"].to_numpy()
    inside = (
        df["longitude"].between(float(coords["longitude"].min()), float(coords["longitude"].max()))
        & df["latitude"].between(float(coords["latitude"].min()), float(coords["latitude"].max()))
        & (t >= coords["time"].values.min())
        & (t <= coords["time"].values.max())
    )
    in_met = inside.groupby(df["flight_id"], sort=False).any()

    # A missing cruise level would make a diversion look contrail-free. Allow
    # the PS fallback below the grid only for low climb/descent waypoints.
    pressure = units.ft_to_pl(df["altitude_ft"].to_numpy())
    covered = inside & (pressure >= float(coords["level"].min())) & (
        (pressure <= float(coords["level"].max())) | (df["altitude_ft"] < 25_000)
    )
    if not covered.all():
        message = f"{(~covered).sum()} waypoint(s) outside the weather domain in space or time"
        if strict:
            raise ValueError(message)
        if (in_met & ~covered.groupby(df["flight_id"], sort=False).all()).any():
            warnings.warn(f"{message}. Contrail results may be incomplete.", stacklevel=3)

    for mask, reason in (
        (~type_ok, "aircraft type not supported by the PS model"),
        (~long_enough, "fewer than 2 waypoints"),
        (~in_met, "outside the weather domain"),
    ):
        if mask.any():
            ids = list(mask[mask].index)
            if strict:
                raise ValueError(f"{len(ids)} unevaluable flight(s) ({reason}): {ids[:5]}")
            warnings.warn(
                f"{len(ids)} flight(s) skipped ({reason}), results set to 0: "
                f"{ids[:5]}{' ...' if len(ids) > 5 else ''}",
                stacklevel=3,
            )
    return type_ok & long_enough & in_met


def _run_cocip(
    sub: pd.DataFrame,
    met: MetDataset,
    rad: MetDataset,
    *,
    humidity_scaling: Any,
    max_age: np.timedelta64,
) -> pd.DataFrame:
    """Run PSFlight + CoCiP once on all flights of ``sub`` (Fleet mode).

    Returns one row per waypoint with ``flight_id, waypoint, ef,
    fuel_kg_segment, contrail_length_segment``.
    """
    fl_attrs = {
        fid: {"flight_id": fid, "aircraft_type": ac}
        for fid, ac in sub.groupby("flight_id", sort=False)["aircraft_type"].first().items()
    }
    fleet = Fleet(
        data={
            "flight_id": sub["flight_id"].to_numpy(),
            "waypoint": sub["waypoint"].to_numpy(),
            "longitude": sub["longitude"].to_numpy(),
            "latitude": sub["latitude"].to_numpy(),
            "altitude_ft": sub["altitude_ft"].to_numpy(),
            "time": sub["time"].to_numpy(),
        },
        fl_attrs=fl_attrs,
    )
    cocip = Cocip(
        met,
        rad,
        humidity_scaling=humidity_scaling,
        aircraft_performance=PSFlight(
            fill_low_altitude_with_isa_temperature=True,
            fill_low_altitude_with_zero_wind=True,
        ),
        max_age=max_age,
        # Explicit defaults that matter here: the trajectory is used as given (no
        # resampling in Cocip), and the input fleet is not modified in place.
        copy_source=True,
        interpolation_bounds_error=False,  # outside the weather data -> NaN, not error
    )
    with warnings.catch_warnings():
        # Empty-slice warnings from the PS model on flights with no cruise segment.
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
        result = cocip.eval(fleet)

    out = result.dataframe
    fid = out["flight_id"].to_numpy()
    t = out["time"].to_numpy()
    # Duration of the segment starting at each waypoint (0 on the last of each flight).
    same_next = np.zeros(len(out), dtype=bool)
    same_next[:-1] = fid[:-1] == fid[1:]
    dt = np.zeros(len(out))
    dt[:-1] = (t[1:] - t[:-1]) / np.timedelta64(1, "s")
    dt = np.where(same_next, dt, 0.0)

    fuel_flow = out["fuel_flow"].to_numpy(dtype=float)
    invalid = same_next & (~np.isfinite(fuel_flow) | (fuel_flow < 0))
    if invalid.any():
        raise ValueError(f"Invalid PS fuel flow on {invalid.sum()} flight segment(s)")
    fuel_flow = np.where(same_next, fuel_flow, 0.0)
    seg_len = np.nan_to_num(out["segment_length"].to_numpy(dtype=float))
    seg_len = np.where(same_next, seg_len, 0.0)
    if "contrail_age" in out:
        age = out["contrail_age"].to_numpy()
        persistent = np.nan_to_num(age / np.timedelta64(1, "s")) > 0
    else:  # no contrail at all in this batch
        persistent = np.zeros(len(out), dtype=bool)
    ef = out["ef"].to_numpy(dtype=float) if "ef" in out else np.zeros(len(out))

    return pd.DataFrame(
        {
            "flight_id": fid,
            "waypoint": out["waypoint"].to_numpy(),
            "ef": ef,
            "fuel_kg_segment": fuel_flow * dt,
            "contrail_length_segment": np.where(persistent, seg_len, 0.0),
        }
    )
