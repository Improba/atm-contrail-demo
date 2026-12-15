"""Export trajectories to the SO6 "m1" segment format, and read them back.

SO6 is the flat text format used by EUROCONTROL NEST-family tools (and the DDR
"m1" files): one line per segment between two consecutive trajectory points,
fields separated by single blanks. Field order (20 fields):

     1 segment identifier   "<first point name>_<last point name>"
     2 origin               ICAO code
     3 destination          ICAO code
     4 aircraft type        ICAO type designator
     5 begin time           HHMMSS, zero padded
     6 end time             HHMMSS, zero padded
     7 begin flight level   integer, 1 to 3 digits (hundreds of feet)
     8 end flight level     integer
     9 status               0 = climb, 1 = descent, 2 = cruise
    10 callsign
    11 begin date           YYMMDD
    12 end date             YYMMDD (differs from begin date across midnight)
    13 begin latitude       decimal minutes of arc
    14 begin longitude      decimal minutes of arc
    15 end latitude         decimal minutes of arc
    16 end longitude        decimal minutes of arc
    17 flight identifier    integer, unique per flight
    18 sequence             starts at 1 for each flight, +1 per line
    19 segment length       nautical miles
    20 parity / colour      0 to 9 (0 = none); always 0 here

Sources:
  * DDR so6 description (field list, formats, units, status codes):
    https://undefiened.github.io/tnk055/DDR_so6_description.pdf
  * R package ``trrrj`` (EUROCONTROL PRU), ``read_so6()``, an open-source
    reader with the same 20 fields; it divides coordinates by 60 to get degrees:
    https://github.com/euctrl-pru/trrrj/blob/HEAD/R/so6.R
  * EUROCONTROL NEST user guide (not consulted directly; no public copy found).

Conventions that are NOT confirmed by the sources, and the choices made here:
  * Longitude sign: east positive, west negative (assumed, as for latitude).
  * Flight level = altitude_ft / 100 rounded to an integer, so reading back
    loses altitude detail below 100 ft.
  * Times are naive UTC and rounded to whole seconds. Waypoints falling in the
    same rounded second are merged, preserving departure and arrival positions.
  * Point names are synthetic ("P000001", ...), unique within a flight; the
    sources do not say what names are expected for free-form points.
  * Status is derived from the flight-level change of each segment (the
    sources do not define a threshold): FL up = 0, FL down = 1, otherwise 2.
  * The flight identifier must be numeric, so string ``flight_id`` values are
    mapped to 1..N in table order; ``read_so6`` returns them as strings of
    these numbers. A flight id that is already a decimal integer is kept.
  * Segment length is the horizontal great-circle distance (spherical earth,
    R = 3440.065 NM); the 3D length is not used.
  * An empty callsign is written as "-" and read back as an empty string.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

__all__ = ["write_so6", "read_so6"]

EARTH_RADIUS_NM = 3440.065
CLIMB, DESCENT, CRUISE = 0, 1, 2

_COLUMNS = [
    "segment_id", "origin", "destination", "aircraft_type", "time_begin",
    "time_end", "fl_begin", "fl_end", "status", "callsign", "date_begin",
    "date_end", "lat_begin", "lon_begin", "lat_end", "lon_end", "flight_id",
    "sequence", "length_nm", "parity",
]


def _haversine_nm(lat1, lon1, lat2, lon2):
    """Great-circle distance in nautical miles (arrays or scalars, degrees)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat = p2 - p1
    dlon = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_NM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _status(fl_begin: int, fl_end: int) -> int:
    if fl_end > fl_begin:
        return CLIMB
    if fl_end < fl_begin:
        return DESCENT
    return CRUISE


def _decimate(flight: pd.DataFrame, seconds: float) -> pd.DataFrame:
    """Thin one flight: keep first/last point, points at least ``seconds``
    after the previously kept one, and points where the vertical phase
    (climb / level / descent) changes, so level changes stay exact."""
    n = len(flight)
    if n <= 2:
        return flight
    t = flight["time"].to_numpy("datetime64[s]").astype("int64")
    fl = np.rint(flight["altitude_ft"].to_numpy() / 100.0).astype(int)
    phase = np.sign(np.diff(fl))  # phase of segment (i, i+1)
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    keep[1:-1] = phase[:-1] != phase[1:]
    last = t[0]
    for i in range(1, n - 1):
        if keep[i] or t[i] - last >= seconds:
            keep[i] = True
            last = t[i]
    return flight[keep]


def write_so6(traj: pd.DataFrame, path, decimate_seconds: float | None = None) -> int:
    """Write the trajectory table to ``path`` in SO6 format.

    Returns the number of segments (lines) written. Flights with a single
    point produce no segment. ``decimate_seconds`` optionally thins each
    flight, keeping start, end and vertical phase changes.
    """
    traj = traj.sort_values(["flight_id", "time"], kind="stable")
    lines: list[str] = []
    numeric_ids: dict[str, int] = {}
    next_id = 1
    for fid, flight in traj.groupby("flight_id", sort=False):
        fid_s = str(fid)
        if fid_s.isdigit():
            number = int(fid_s)
        else:
            number = next_id
        next_id = max(next_id, number) + 1
        if number in numeric_ids.values():
            raise ValueError(f"flight_id {fid!r} maps to an already used number {number}")
        numeric_ids[fid_s] = number

        if decimate_seconds:
            flight = _decimate(flight, decimate_seconds)
        if len(flight) < 2:
            continue
        time = flight["time"].dt.round("s")
        # A final fractional minute may round to the same second as the
        # preceding sample. Keep the actual arrival and avoid zero-time legs.
        if time.duplicated().any():
            if time.iloc[0] == time.iloc[-1]:
                raise ValueError(f"flight {fid!r} is shorter than SO6 time resolution")
            keep = ~time.duplicated(keep="last")
            keep[time == time.iloc[0]] = False
            keep.iloc[0] = True
            flight, time = flight[keep], time[keep]
        stamps = [t.strftime("%y%m%d%H%M%S") for t in time]
        lat = flight["latitude"].to_numpy(float)
        lon = flight["longitude"].to_numpy(float)
        fl = np.rint(flight["altitude_ft"].to_numpy(float) / 100.0).astype(int)
        first = flight.iloc[0]
        callsign = str(first["callsign"]).strip().replace(" ", "") or "-"
        head = (str(first["origin"]), str(first["destination"]), str(first["aircraft_type"]))
        dist = _haversine_nm(lat[:-1], lon[:-1], lat[1:], lon[1:])
        for i in range(len(flight) - 1):
            fields = (
                f"P{i + 1:06d}_P{i + 2:06d}", *head,
                stamps[i][6:], stamps[i + 1][6:],
                str(fl[i]), str(fl[i + 1]), str(_status(fl[i], fl[i + 1])),
                callsign,
                stamps[i][:6], stamps[i + 1][:6],
                f"{lat[i] * 60:.4f}", f"{lon[i] * 60:.4f}",
                f"{lat[i + 1] * 60:.4f}", f"{lon[i + 1] * 60:.4f}",
                str(number), str(i + 1), f"{dist[i]:.3f}", "0",
            )
            lines.append(" ".join(fields))
    with open(os.fspath(path), "w", encoding="ascii") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def read_so6(path) -> pd.DataFrame:
    """Read an SO6 file back into the trajectory table.

    Waypoints are rebuilt from the segments: the begin point of the first
    segment of a flight, then the end point of every segment.
    """
    raw = pd.read_csv(
        os.fspath(path), sep=r"\s+", header=None, names=_COLUMNS, dtype=str,
        keep_default_na=False,
    )
    if raw.empty:
        return pd.DataFrame(columns=[
            "flight_id", "time", "latitude", "longitude", "altitude_ft",
            "aircraft_type", "origin", "destination", "callsign"])
    raw["sequence"] = raw["sequence"].astype(int)
    raw = raw.sort_values(["flight_id", "sequence"], key=lambda s: s.astype(int) if s.name == "flight_id" else s,
                          kind="stable")
    frames = []
    for fid, seg in raw.groupby("flight_id", sort=False):
        t_begin = pd.to_datetime(seg["date_begin"] + seg["time_begin"], format="%y%m%d%H%M%S")
        t_end = pd.to_datetime(seg["date_end"] + seg["time_end"], format="%y%m%d%H%M%S")
        frames.append(pd.DataFrame({
            "flight_id": fid,
            "time": pd.concat([t_begin.iloc[:1], t_end]).to_numpy(),
            "latitude": np.concatenate([seg["lat_begin"].astype(float).to_numpy()[:1],
                                        seg["lat_end"].astype(float).to_numpy()]) / 60.0,
            "longitude": np.concatenate([seg["lon_begin"].astype(float).to_numpy()[:1],
                                         seg["lon_end"].astype(float).to_numpy()]) / 60.0,
            "altitude_ft": np.concatenate([seg["fl_begin"].astype(float).to_numpy()[:1],
                                           seg["fl_end"].astype(float).to_numpy()]) * 100.0,
            "aircraft_type": seg["aircraft_type"].iloc[0],
            "origin": seg["origin"].iloc[0],
            "destination": seg["destination"].iloc[0],
            "callsign": "" if seg["callsign"].iloc[0] == "-" else seg["callsign"].iloc[0],
        }))
    out = pd.concat(frames, ignore_index=True)
    out["time"] = out["time"].astype("datetime64[ns]")
    return out
