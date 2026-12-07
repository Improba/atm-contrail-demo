"""Synthetic but realistic European traffic.

Flights are drawn between ~30 major airports with a gravity-like model, depart
following a daily demand profile and fly a simple climb / cruise / descent
profile along the great circle. Output follows the trajectory-table contract
described in ``docs/PLAN.md``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Scenario

EARTH_RADIUS_KM = 6371.0
KM_PER_NM = 1.852

# ICAO code: (latitude, longitude, size weight ~ relative traffic volume).
AIRPORTS: dict[str, tuple[float, float, float]] = {
    "LFPG": (49.0097, 2.5479, 10.0),
    "LFPO": (48.7233, 2.3794, 5.0),
    "EGLL": (51.4700, -0.4543, 10.0),
    "EGKK": (51.1481, -0.1903, 5.0),
    "EGCC": (53.3537, -2.2750, 4.0),
    "EIDW": (53.4213, -6.2701, 4.5),
    "EHAM": (52.3105, 4.7683, 9.0),
    "EBBR": (50.9014, 4.4844, 5.0),
    "ELLX": (49.6233, 6.2044, 1.5),
    "EDDF": (50.0379, 8.5622, 9.0),
    "EDDM": (48.3538, 11.7861, 6.0),
    "EDDL": (51.2895, 6.7668, 3.5),
    "EDDK": (50.8659, 7.1427, 2.5),
    "EDDS": (48.6899, 9.2220, 2.0),
    "LSZH": (47.4647, 8.5492, 5.0),
    "LSGG": (46.2381, 6.1089, 3.5),
    "LFMN": (43.6584, 7.2159, 3.5),
    "LFLL": (45.7256, 5.0811, 2.5),
    "LFBO": (43.6293, 1.3638, 3.0),
    "LFBD": (44.8283, -0.7156, 2.5),
    "LFRS": (47.1532, -1.6107, 1.5),
    "LFML": (43.4393, 5.2214, 3.0),
    "LEMD": (40.4936, -3.5668, 8.0),
    "LEBL": (41.2971, 2.0785, 7.0),
    "LIRF": (41.8003, 12.2389, 7.0),
    "LIMC": (45.6306, 8.7281, 5.0),
    "LOWW": (48.1103, 16.5697, 5.0),
    "EKCH": (55.6180, 12.6560, 5.0),
    "ESSA": (59.6519, 17.9186, 4.0),
    "ENGM": (60.1939, 11.1004, 4.0),
    "LPPT": (38.7742, -9.1342, 5.0),
}

# Relative departure demand per UTC hour: quiet at night, peaks morning and evening.
HOURLY_PROFILE = np.array(
    [0.4, 0.2, 0.2, 0.3, 0.8, 2.5, 5.0, 6.5, 6.5, 5.5, 5.0, 5.0,
     5.0, 5.0, 5.0, 5.5, 6.0, 6.5, 6.5, 5.5, 4.0, 2.5, 1.5, 0.8]
)  # fmt: skip

# Narrowbody mix (all supported by pycontrails' PS model) and widebodies for long pairs.
NARROWBODY_MIX = {
    "A320": 0.28, "A20N": 0.15, "A321": 0.10, "A21N": 0.07,
    "B738": 0.20, "B38M": 0.07, "E190": 0.05, "A319": 0.08,
}  # fmt: skip
WIDEBODY_MIX = {"A333": 0.35, "B789": 0.35, "A359": 0.30}

# Typical true airspeed in cruise (knots).
CRUISE_TAS_KT = {
    "A320": 450, "A20N": 455, "A321": 450, "A21N": 455, "B738": 450,
    "B38M": 455, "E190": 430, "A319": 450, "A333": 480, "B789": 485, "A359": 485,
}  # fmt: skip

CLIMB_RATE_FT_MIN = 2000.0
DESCENT_RATE_FT_MIN = 1800.0
CLIMB_SPEED_FACTOR = 0.60  # mean ground speed in climb relative to cruise
DESCENT_SPEED_FACTOR = 0.65
MIN_PAIR_DISTANCE_KM = 300.0
WAYPOINT_STEP_S = 60

_CRUISE_CHOICES_FL = np.array([330, 340, 350, 360, 370, 380, 390])
_CRUISE_WEIGHTS = np.array([0.15, 0.15, 0.2, 0.15, 0.15, 0.1, 0.1])


def _unit_vectors(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def _slerp(v0: np.ndarray, v1: np.ndarray, omega: np.ndarray, frac: np.ndarray) -> np.ndarray:
    """Great-circle interpolation between unit vectors (rows) at fraction ``frac``."""
    sin_o = np.sin(omega)
    sin_o = np.where(sin_o < 1e-12, 1.0, sin_o)
    a = (np.sin((1 - frac) * omega) / sin_o)[:, None]
    b = (np.sin(frac * omega) / sin_o)[:, None]
    return a * v0 + b * v1


def _to_latlon(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lat = np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1)))
    lon = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    return lat, lon


def _initial_bearing_deg(lat1, lon1, lat2, lon2) -> np.ndarray:
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return np.degrees(np.arctan2(y, x)) % 360.0


def _candidate_pairs(scenario: Scenario) -> tuple[list[tuple[str, str]], np.ndarray, np.ndarray]:
    """Ordered airport pairs crossing the bbox, with gravity weights and distances (km)."""
    codes = list(AIRPORTS)
    lat = np.array([AIRPORTS[c][0] for c in codes])
    lon = np.array([AIRPORTS[c][1] for c in codes])
    size = np.array([AIRPORTS[c][2] for c in codes])
    vec = _unit_vectors(lat, lon)

    pairs, weights, dists = [], [], []
    for i in range(len(codes)):
        for j in range(len(codes)):
            if i == j:
                continue
            omega = np.arccos(np.clip(vec[i] @ vec[j], -1, 1))
            dist = omega * EARTH_RADIUS_KM
            if dist < MIN_PAIR_DISTANCE_KM:
                continue
            # Sample the route about every 5 km and require it to cross the bbox.
            frac = np.linspace(0, 1, int(dist / 5) + 2)
            pts = _slerp(vec[i][None], vec[j][None], np.full_like(frac, omega), frac)
            plat, plon = _to_latlon(pts)
            inside = (
                (plat >= scenario.lat_min) & (plat <= scenario.lat_max)
                & (plon >= scenario.lon_min) & (plon <= scenario.lon_max)
            )  # fmt: skip
            if inside.sum() < 5:
                continue
            pairs.append((codes[i], codes[j]))
            # Gravity-like: product of sizes, decaying with distance.
            weights.append(size[i] * size[j] * np.exp(-dist / 2000.0))
            dists.append(dist)
    w = np.array(weights)
    return pairs, w / w.sum(), np.array(dists)


def _draw_types(rng: np.random.Generator, dist_km: np.ndarray) -> np.ndarray:
    n = len(dist_km)
    narrow = rng.choice(list(NARROWBODY_MIX), size=n, p=list(NARROWBODY_MIX.values()))
    wide = rng.choice(list(WIDEBODY_MIX), size=n, p=list(WIDEBODY_MIX.values()))
    p_wide = np.clip((dist_km - 1500.0) / 1000.0, 0.0, 1.0) * 0.3
    return np.where(rng.random(n) < p_wide, wide, narrow)


def _draw_cruise_fl(rng: np.random.Generator, bearing: np.ndarray, feasible_fl: np.ndarray):
    """Cruise FL following the semicircular rule (eastbound odd, westbound even thousands)."""
    n = len(bearing)
    fl = rng.choice(_CRUISE_CHOICES_FL, size=n, p=_CRUISE_WEIGHTS)
    eastbound = bearing < 180.0
    # Odd thousands (FL330, 350...) eastbound, even (FL340, 360...) westbound.
    wanted_odd = eastbound
    is_odd = (fl // 10) % 2 == 1
    fl = np.where(is_odd == wanted_odd, fl, fl - 10)
    fl = np.minimum(fl, feasible_fl)
    # Re-apply the rule after capping: feasible_fl is a multiple of 10, step down if needed.
    is_odd = (fl // 10) % 2 == 1
    return np.where(is_odd == wanted_odd, fl, fl - 10)


def generate_traffic(scenario: Scenario) -> pd.DataFrame:
    """Generate the synthetic trajectory table for ``scenario``.

    Returns one row per waypoint (60 s apart) with columns ``flight_id, time,
    latitude, longitude, altitude_ft, aircraft_type, origin, destination,
    callsign``, sorted by ``flight_id`` and ``time``. Deterministic given
    ``scenario.seed``.
    """
    rng = np.random.default_rng(scenario.seed)
    n = scenario.n_flights
    pairs, pair_p, pair_dist = _candidate_pairs(scenario)

    idx = rng.choice(len(pairs), size=n, p=pair_p)
    orig = np.array([pairs[k][0] for k in idx])
    dest = np.array([pairs[k][1] for k in idx])
    dist_km = pair_dist[idx]
    dist_nm = dist_km / KM_PER_NM

    # Departure time: hour from the daily profile, uniform within the hour.
    hour = rng.choice(24, size=n, p=HOURLY_PROFILE / HOURLY_PROFILE.sum())
    dep_s = np.sort(hour * 3600.0 + rng.uniform(0, 3600.0, size=n))
    # (sorted so flight ids follow departure order)

    ac_type = _draw_types(rng, dist_km)
    tas = np.array([CRUISE_TAS_KT[t] for t in ac_type]) * rng.uniform(0.97, 1.03, size=n)

    lat0 = np.array([AIRPORTS[c][0] for c in orig])
    lon0 = np.array([AIRPORTS[c][1] for c in orig])
    lat1 = np.array([AIRPORTS[c][0] for c in dest])
    lon1 = np.array([AIRPORTS[c][1] for c in dest])
    bearing = _initial_bearing_deg(lat0, lon0, lat1, lon1)

    # Highest level whose climb + descent fits in 80 % of the route length.
    # Distance covered per 10 FL (1000 ft) of climb and of descent, in nm.
    d_per_fl = (
        1000.0 / CLIMB_RATE_FT_MIN * CLIMB_SPEED_FACTOR * tas / 60.0
        + 1000.0 / DESCENT_RATE_FT_MIN * DESCENT_SPEED_FACTOR * tas / 60.0
    )
    feasible_fl = np.maximum(np.floor(0.8 * dist_nm / d_per_fl) * 10, 150).astype(int)
    cruise_fl = _draw_cruise_fl(rng, bearing, feasible_fl)
    cruise_ft = cruise_fl * 100.0

    # Phase durations (minutes) and distances (nm).
    t_climb = cruise_ft / CLIMB_RATE_FT_MIN
    t_desc = cruise_ft / DESCENT_RATE_FT_MIN
    d_climb = CLIMB_SPEED_FACTOR * tas * t_climb / 60.0
    d_desc = DESCENT_SPEED_FACTOR * tas * t_desc / 60.0
    t_cruise = (dist_nm - d_climb - d_desc) / tas * 60.0
    duration_s = (t_climb + t_cruise + t_desc) * 60.0

    # Waypoints every 60 s plus the exact arrival point.
    n_pts = np.ceil(duration_s / WAYPOINT_STEP_S).astype(int) + 1
    fid = np.repeat(np.arange(n), n_pts)
    start = np.cumsum(n_pts) - n_pts
    k = np.arange(n_pts.sum()) - np.repeat(start, n_pts)
    t_s = np.minimum(k * float(WAYPOINT_STEP_S), duration_s[fid])
    t_min = t_s / 60.0

    # Altitude and along-track distance by phase.
    tc, tcr = t_climb[fid], t_cruise[fid]
    v, cft = tas[fid], cruise_ft[fid]
    in_climb = t_min < tc
    in_cruise = ~in_climb & (t_min < tc + tcr)
    t_after = np.maximum(t_min - tc - tcr, 0.0)
    alt = np.where(
        in_climb,
        CLIMB_RATE_FT_MIN * t_min,
        np.where(in_cruise, cft, np.maximum(cft - DESCENT_RATE_FT_MIN * t_after, 0.0)),
    )
    alt = np.where(t_s >= duration_s[fid], 0.0, alt)  # exactly on the ground at arrival
    s_nm = np.where(
        in_climb,
        CLIMB_SPEED_FACTOR * v * t_min / 60.0,
        np.where(
            in_cruise,
            d_climb[fid] + v * (t_min - tc) / 60.0,
            d_climb[fid] + v * tcr / 60.0 + DESCENT_SPEED_FACTOR * v * t_after / 60.0,
        ),
    )
    frac = np.clip(s_nm / dist_nm[fid], 0.0, 1.0)

    v0 = _unit_vectors(lat0, lon0)
    v1 = _unit_vectors(lat1, lon1)
    omega = dist_km / EARTH_RADIUS_KM
    pos = _slerp(v0[fid], v1[fid], omega[fid], frac)
    lat, lon = _to_latlon(pos)

    day_start = np.datetime64(scenario.start.to_datetime64(), "ns")
    time = day_start + np.round((dep_s[fid] + t_s) * 1e9).astype("timedelta64[ns]")

    flight_ids = np.array([f"F{i:05d}" for i in range(n)])
    callsigns = np.array([f"DMO{x}" for x in rng.integers(1000, 10000, size=n)])
    return pd.DataFrame(
        {
            "flight_id": flight_ids[fid],
            "time": time,
            "latitude": lat,
            "longitude": lon,
            "altitude_ft": alt,
            "aircraft_type": ac_type[fid],
            "origin": orig[fid],
            "destination": dest[fid],
            "callsign": callsigns[fid],
        }
    )


def flight_duration_minutes(df: pd.DataFrame) -> pd.Series:
    """Gate-to-gate-like duration (first to last waypoint) per flight, in minutes."""
    g = df.groupby("flight_id", sort=True)["time"]
    return (g.max() - g.min()).dt.total_seconds() / 60.0
