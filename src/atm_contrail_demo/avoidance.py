"""Contrail avoidance by small cruise flight-level changes.

The idea, for a non-specialist reader
-------------------------------------
Most aircraft contrails vanish within minutes. A small share of flights, however,
cross thin layers of very humid, cold air ("ice-supersaturated regions") where the
contrail persists for hours, spreads into cirrus-like cloud and, on balance, traps
heat. These layers are usually only a few thousand feet thick, so a flight that
climbs or descends by 2,000 ft while it crosses one often avoids most of its
warming contrail.

The price is a little extra fuel, hence extra CO2, because the aircraft is no
longer at its preferred level. Avoidance is only worthwhile when the contrail
warming avoided outweighs the warming of that extra CO2. This module makes that
comparison flight by flight:

1. **Candidates.** Flights whose baseline contrails have a positive (warming)
   energy forcing.
2. **Avoidance window.** For each candidate, the part of the cruise during which
   it formed contrails, widened by a safety margin (5 minutes by default) on each
   side and kept inside the level cruise.
3. **Options.** The cruise is shifted by each offset (default -2000, +2000, -4000,
   +4000 ft) over that window. The aircraft starts changing level before the
   window, at a realistic vertical rate (1000 ft/min up, 1500 ft/min down by
   default), reaches the new level at the start of the window and comes back after
   it. Options that would exceed the aircraft type's ceiling or go below a minimum
   cruise level are not considered.
4. **Choice.** Each option is evaluated with the same contrail and fuel model as the
   baseline. The option that minimises
   ``contrail energy forcing + CO2 energy-forcing equivalent of the fuel burnt`` is
   kept; if no option beats the baseline, the flight is left unchanged.

Offsets are multiples of 2000 ft so the semicircular rule is kept: an eastbound
flight on an odd level (FL350) moves to another odd level (FL330, FL370, FL310,
FL390), a westbound flight stays on even levels. Offsets of +/-4000 ft also keep
the parity; offsets of +/-1000 ft would not, and trigger a warning.

Simplifications (stated on purpose)
-----------------------------------
- Changes are **vertical only**: the lateral path and the time stamps of every
  waypoint are kept. In reality speed changes slightly with altitude; over a
  window of tens of minutes this shifts timings by well under a minute.
- The cruise is the level part of the profile at the flight's highest altitude
  (the synthetic traffic has one cruise level; step climbs are not modelled).
- Transitions are placed inside that cruise; climb and descent are untouched.
- Each flight is optimised on its own: no air traffic control constraint or
  interaction between flights is applied here. Whether the resulting traffic
  overloads sectors is exactly what the next step of the pipeline measures.

Cost of evaluation
------------------
Running the contrail model (CoCiP) is expensive, so evaluations are batched: for
each offset, one trajectory table holding all candidates shifted by that offset is
built and passed to the evaluator once. Flights are independent in the contrail
model, so batching does not change the per-flight results.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CO2 equivalence
# ---------------------------------------------------------------------------

#: Absolute global warming potential of CO2 over 100 years (W m-2 yr per kg CO2),
#: IPCC AR6 WGI Table 7.SM.7, corrected in the errata of 7 October 2025, p. 5.
#: https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_Errata.pdf#page=5
AGWP100_CO2_W_M2_YR_PER_KG = 0.0930e-12
#: Earth surface area (m2).
EARTH_SURFACE_M2 = 5.101e14
#: Seconds in a (Julian) year.
SECONDS_PER_YEAR = 365.25 * 24 * 3600.0

#: Energy-forcing equivalent of emitting 1 kg of CO2, in joules (~1.50e9 J/kg).
#:
#: CoCiP reports contrail climate impact as an *energy forcing* (EF, joules): the
#: radiative forcing of the contrail integrated over its area and lifetime
#: (Schumann, 2012; Teoh et al., 2020, Environ. Sci. Technol. 54, 2941-2950).
#: To put CO2 on the same scale, its absolute global warming potential (the
#: radiative forcing of 1 kg integrated over a time horizon, in W m-2 yr) is
#: multiplied by the Earth's surface area and the number of seconds in a year.
#: Borella et al. (2024, Atmos. Chem. Phys. 24, 9401-9417) show that a contrail's EF,
#: converted the same way, is almost equal to its AGWP for any horizon longer than
#: a year, so comparing contrail EF with this value is a GWP100-style comparison.
#:
#: Uncertainty and choices, honestly:
#: - The time horizon matters a lot. Over 20 years CO2 counts about 3.7 times
#:   less (AGWP20 = 2.53e-14 W m-2 yr/kg, same table), which makes avoidance look much more
#:   attractive. 100 years is the usual policy convention and the conservative
#:   choice here.
#: - No efficacy factor is applied to contrails. Contrail cirrus warms the surface
#:   less per unit forcing than CO2 (efficacy ~0.4 in Lee et al., 2021, Atmos.
#:   Environ. 244, 117834); applying it would roughly halve the contrail term and
#:   reduce the number of flights worth rerouting.
#: - Contrail EF itself carries a large uncertainty (factor ~2 or more) from
#:   humidity fields and soot emissions.
#: The constant is a parameter of :func:`plan_avoidance`, so these choices can be
#: changed without touching the code.
CO2_EF_J_PER_KG_CO2 = AGWP100_CO2_W_M2_YR_PER_KG * EARTH_SURFACE_M2 * SECONDS_PER_YEAR

#: AGWP of CO2 over 20 years, from the same corrected table.
AGWP20_CO2_W_M2_YR_PER_KG = 0.0253e-12
#: Energy-forcing equivalent of 1 kg of CO2 over a 20-year horizon (~4.07e8 J/kg).
CO2_EF20_J_PER_KG_CO2 = AGWP20_CO2_W_M2_YR_PER_KG * EARTH_SURFACE_M2 * SECONDS_PER_YEAR
#: Efficacy of contrail cirrus (ratio of effective to plain radiative forcing,
#: Lee et al., 2021). Passed as ``efficacy`` to :func:`plan_avoidance`, it scales the
#: contrail term of the climate cost.
CONTRAIL_EFFICACY_LEE2021 = 0.42

# ---------------------------------------------------------------------------
# Aircraft and procedure limits
# ---------------------------------------------------------------------------

#: Certified maximum operating altitude, as flight level (rounded down), per ICAO type.
MAX_FL_BY_TYPE: dict[str, int] = {
    # Airbus A320 family: 39,800 ft.
    "A319": 398, "A320": 398, "A321": 398, "A20N": 398, "A21N": 398,
    # Boeing 737 NG / MAX and Embraer E190: 41,000 ft.
    "B738": 410, "B38M": 410, "E190": 410,
    # Widebodies.
    "A333": 410, "A359": 430, "B789": 430,
}  # fmt: skip
#: Ceiling used for types missing from the table.
DEFAULT_MAX_FL = 410
#: Lowest flight level an avoidance option may use.
DEFAULT_MIN_FL = 250

DEFAULT_OFFSETS_FT: tuple[int, ...] = (-2000, 2000, -4000, 4000)

# Tolerance used to detect the level cruise (feet).
_LEVEL_TOL_FT = 50.0


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


class ContrailResultLike(Protocol):
    """What the evaluator must return (``contrails.ContrailResult`` fits).

    - ``per_flight``: columns ``flight_id, fuel_kg, co2_kg, contrail_ef_J,
      contrail_length_m``.
    - ``per_waypoint``: columns ``flight_id, time, ef_J``, aligned with the
      waypoints of the evaluated table.
    """

    per_flight: pd.DataFrame
    per_waypoint: pd.DataFrame


#: Callable mapping a trajectory table to its contrail and fuel result.
Evaluator = Callable[[pd.DataFrame], ContrailResultLike]


@dataclass
class AvoidanceResult:
    """Output of :func:`plan_avoidance`.

    - ``traj``: the full trajectory table; rerouted flights have their altitudes
      replaced, every other row is identical to the input.
    - ``decisions``: one row per candidate flight.
    - ``summary``: network-level figures (see :func:`plan_avoidance`).
    """

    traj: pd.DataFrame
    decisions: pd.DataFrame
    summary: dict
    #: Per-flight result of every evaluated option, by offset (feet). Pass it back as
    #: ``option_results`` to :func:`plan_avoidance` to change the decision rule
    #: (climate metric, efficacy) without running the contrail model again.
    option_results: dict[float, pd.DataFrame] = field(default_factory=dict)


DECISION_COLUMNS = [
    "flight_id", "chosen_offset_ft", "window_start", "window_end",
    "ef_before_J", "ef_after_J", "fuel_before_kg", "fuel_after_kg",
    "net_before", "net_after",
]  # fmt: skip


# ---------------------------------------------------------------------------
# Geometry of one option
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Window:
    start: pd.Timestamp  # avoidance window (new level held in between)
    end: pd.Timestamp
    cruise_start: pd.Timestamp
    cruise_end: pd.Timestamp
    cruise_alt_ft: float


def _cruise_bounds(times: np.ndarray, alt: np.ndarray) -> tuple[int, int, float]:
    """Indices of the first and last waypoint of the level cruise, and its altitude."""
    top = float(alt.max())
    level = np.flatnonzero(np.abs(alt - top) <= _LEVEL_TOL_FT)
    return int(level[0]), int(level[-1]), top


def _avoidance_window(
    times: np.ndarray, alt: np.ndarray, ef: np.ndarray, margin_min: float
) -> _Window | None:
    """Window covering the cruise waypoints with ef > 0, plus margins, clipped to cruise."""
    i0, i1, top = _cruise_bounds(times, alt)
    in_cruise = np.zeros(len(alt), dtype=bool)
    in_cruise[i0 : i1 + 1] = True
    hot = np.flatnonzero((ef > 0) & in_cruise)
    if hot.size == 0:
        return None
    margin = np.timedelta64(int(round(margin_min * 60e9)), "ns")
    cs, ce = times[i0], times[i1]
    ws = max(times[hot[0]] - margin, cs)
    we = min(times[hot[-1]] + margin, ce)
    return _Window(pd.Timestamp(ws), pd.Timestamp(we), pd.Timestamp(cs), pd.Timestamp(ce), top)


def _offset_delta(
    times: np.ndarray,
    window: _Window,
    offset_ft: float,
    climb_rate_fpm: float,
    descent_rate_fpm: float,
) -> np.ndarray | None:
    """Altitude change to add to each waypoint, or None if the option does not fit.

    The change is a trapezoid: it ramps linearly (at the climb or descent rate) to
    ``offset_ft`` before the window, holds it over the window and ramps back after.
    Ramps are kept inside the level cruise; if they do not fit, the window is
    shrunk, and the option is rejected when nothing is left.
    """
    rate_in = climb_rate_fpm if offset_ft > 0 else descent_rate_fpm
    rate_out = descent_rate_fpm if offset_ft > 0 else climb_rate_fpm
    t_in = abs(offset_ft) / rate_in  # minutes
    t_out = abs(offset_ft) / rate_out
    t = (times - times[0]) / np.timedelta64(60, "s")  # minutes since first waypoint
    t0 = times[0]
    to_min = lambda ts: (ts.to_datetime64() - t0) / np.timedelta64(60, "s")  # noqa: E731
    ws = max(to_min(window.start), to_min(window.cruise_start) + t_in)
    we = min(to_min(window.end), to_min(window.cruise_end) - t_out)
    if we < ws:
        return None
    ramp_up = (t - (ws - t_in)) / t_in
    ramp_down = ((we + t_out) - t) / t_out
    return offset_ft * np.clip(np.minimum(ramp_up, ramp_down), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def _per_flight(result: ContrailResultLike) -> pd.DataFrame:
    pf = result.per_flight.set_index("flight_id")
    return pf[["fuel_kg", "co2_kg", "contrail_ef_J"]].astype(float)


def plan_avoidance(
    traj: pd.DataFrame,
    baseline: ContrailResultLike,
    evaluator: Evaluator | None,
    *,
    offsets_ft: Sequence[float] = DEFAULT_OFFSETS_FT,
    ef_threshold_J: float = 0.0,
    co2_ef_J_per_kg_co2: float = CO2_EF_J_PER_KG_CO2,
    max_fl_by_type: dict[str, int] | None = None,
    min_fl: int = DEFAULT_MIN_FL,
    climb_rate_fpm: float = 1000.0,
    descent_rate_fpm: float = 1500.0,
    margin_min: float = 5.0,
    efficacy: float = 1.0,
    option_results: dict[float, pd.DataFrame] | None = None,
) -> AvoidanceResult:
    """Choose, for each warming-contrail flight, the best cruise level offset.

    Parameters
    ----------
    traj
        Trajectory table (see ``docs/PLAN.md``) that produced ``baseline``.
    baseline
        Contrail and fuel result of ``traj`` (``contrails.ContrailResult``).
    evaluator
        Callable returning a result of the same kind for any trajectory table. It is
        called once per offset with every candidate that can use that offset.
    offsets_ft
        Cruise altitude offsets to try (feet). Multiples of 2000 ft keep the
        semicircular rule.
    ef_threshold_J
        Flights whose baseline contrail EF exceeds this value are candidates.
    co2_ef_J_per_kg_co2
        Energy-forcing equivalent of 1 kg of CO2 (see :data:`CO2_EF_J_PER_KG_CO2`).
    max_fl_by_type, min_fl
        Altitude limits; options outside them are skipped for that flight.
    climb_rate_fpm, descent_rate_fpm
        Vertical rates of the level changes (ft/min).
    margin_min
        Minutes added on each side of the contrail-forming segment.
    efficacy
        Weight of the contrail EF in the climate cost (1 = plain EF; 0.42 = contrail
        cirrus efficacy of Lee et al., 2021). Candidates are still selected on the
        plain EF.
    option_results
        Per-flight results of the options from an earlier call with the same
        ``traj``, ``baseline`` and option parameters
        (:attr:`AvoidanceResult.option_results`). Offsets found there are not
        evaluated again; ``evaluator`` may then be None.

    Returns
    -------
    AvoidanceResult
        ``summary`` holds ``n_flights, n_candidates, n_rerouted, share_rerouted``
        (rerouted / all flights), ``contrail_ef_before_J, contrail_ef_after_J,
        contrail_ef_reduction_J, contrail_ef_reduction_pct, fuel_before_kg,
        fuel_after_kg, extra_fuel_kg, extra_fuel_pct, net_before_J, net_after_J,
        net_change_J, net_change_pct`` (totals over all flights; net = efficacy x
        contrail EF + CO2 equivalent, in J), ``warming_ef_before_J,
        warming_ef_after_J, warming_ef_removed_J`` (sum of the positive per-flight
        contrail EF only, before efficacy) and the ``co2_ef_J_per_kg_co2`` and
        ``efficacy`` used.
    """
    ceilings = {**MAX_FL_BY_TYPE, **(max_fl_by_type or {})}
    offsets = [float(o) for o in offsets_ft if o != 0]
    for o in offsets:
        if o % 2000 != 0:
            warnings.warn(
                f"offset {o:+.0f} ft is not a multiple of 2000 ft: it breaks the "
                "semicircular (odd/even level) rule",
                stacklevel=2,
            )

    base_pf = _per_flight(baseline)
    net = lambda pf: efficacy * pf["contrail_ef_J"] + co2_ef_J_per_kg_co2 * pf["co2_kg"]  # noqa: E731
    base_net = net(base_pf)

    eligible = set(base_pf.index[base_pf["contrail_ef_J"] > ef_threshold_J])
    candidates = [f for f in pd.unique(traj["flight_id"]) if f in eligible]

    # Per-waypoint EF of the candidates, aligned with traj rows.
    cand_mask = traj["flight_id"].isin(candidates).to_numpy()
    cand = traj.loc[cand_mask, ["flight_id", "time", "altitude_ft", "aircraft_type"]]
    pw = baseline.per_waypoint[["flight_id", "time", "ef_J"]]
    pw = pw.groupby(["flight_id", "time"], sort=False, as_index=False)["ef_J"].sum()
    ef_wp = cand[["flight_id", "time"]].merge(pw, on=["flight_id", "time"], how="left")
    ef_wp = np.nan_to_num(ef_wp["ef_J"].to_numpy(dtype=float))

    # Windows and per-offset altitude profiles of every candidate.
    windows: dict[str, _Window | None] = {}
    rows: dict[str, np.ndarray] = {}  # positional rows in traj
    options: dict[float, dict[str, np.ndarray]] = {o: {} for o in offsets}
    positions = np.flatnonzero(cand_mask)
    fid_arr = cand["flight_id"].to_numpy()
    if len(fid_arr):
        starts = np.flatnonzero(np.r_[True, fid_arr[1:] != fid_arr[:-1]])
    else:  # no candidate: nothing to plan
        starts = np.array([], dtype=int)
    ends = np.r_[starts[1:], len(fid_arr)]
    times_all = cand["time"].to_numpy()
    alt_all = cand["altitude_ft"].to_numpy(dtype=float)
    types_all = cand["aircraft_type"].to_numpy()
    for a, b in zip(starts, ends):
        fid = fid_arr[a]
        times, alt = times_all[a:b], alt_all[a:b]
        rows[fid] = positions[a:b]
        win = _avoidance_window(times, alt, ef_wp[a:b], margin_min)
        windows[fid] = win
        if win is None:
            continue
        ceiling_ft = 100.0 * ceilings.get(types_all[a], DEFAULT_MAX_FL)
        for o in offsets:
            new_level = win.cruise_alt_ft + o
            if new_level > ceiling_ft or new_level < 100.0 * min_fl:
                continue
            delta = _offset_delta(times, win, o, climb_rate_fpm, descent_rate_fpm)
            if delta is not None:
                options[o][fid] = alt + delta

    # Batched evaluation: one evaluator call per offset.
    alt_col = traj.columns.get_loc("altitude_ft")
    option_pf: dict[float, pd.DataFrame] = {}
    for o in offsets:
        if not options[o]:
            continue
        if option_results is not None and o in option_results:
            option_pf[o] = option_results[o]
            continue
        if evaluator is None:
            raise ValueError(f"no evaluator and no cached result for offset {o:+.0f} ft")
        fids = list(options[o])
        idx = np.concatenate([rows[f] for f in fids])
        table = traj.iloc[idx].copy()
        table.iloc[:, alt_col] = np.concatenate([options[o][f] for f in fids])
        option_pf[o] = _per_flight(evaluator(table.reset_index(drop=True)))

    # Choice per flight.
    out_alt = traj["altitude_ft"].to_numpy(dtype=float, copy=True)
    changed = False
    records = []
    option_net = {o: net(pf) for o, pf in option_pf.items()}
    for fid in candidates:
        b = base_pf.loc[fid]
        best_o, best = 0.0, b
        best_net = base_net.loc[fid]
        for o, pf in option_pf.items():
            if fid not in options[o] or fid not in pf.index:
                continue
            n = option_net[o].loc[fid]
            if n < best_net:
                best_o, best, best_net = o, pf.loc[fid], n
        if best_o != 0:
            out_alt[rows[fid]] = options[best_o][fid]
            changed = True
        win = windows[fid]
        records.append(
            {
                "flight_id": fid,
                "chosen_offset_ft": best_o,
                "window_start": win.start if win else pd.NaT,
                "window_end": win.end if win else pd.NaT,
                "ef_before_J": b["contrail_ef_J"],
                "ef_after_J": best["contrail_ef_J"],
                "fuel_before_kg": b["fuel_kg"],
                "fuel_after_kg": best["fuel_kg"],
                "net_before": base_net.loc[fid],
                "net_after": best_net,
            }
        )
    decisions = pd.DataFrame.from_records(records, columns=DECISION_COLUMNS)
    decisions["window_start"] = pd.to_datetime(decisions["window_start"])
    decisions["window_end"] = pd.to_datetime(decisions["window_end"])

    out = traj.copy()
    if changed:
        out["altitude_ft"] = out_alt.astype(traj["altitude_ft"].dtype)

    summary = _summary(base_pf, base_net, decisions, co2_ef_J_per_kg_co2, efficacy)
    return AvoidanceResult(
        traj=out, decisions=decisions, summary=summary, option_results=option_pf
    )


def _summary(
    base_pf: pd.DataFrame,
    base_net: pd.Series,
    decisions: pd.DataFrame,
    k_co2: float,
    efficacy: float = 1.0,
) -> dict:
    """Network totals before and after avoidance (over all flights of the baseline)."""
    ef0 = float(base_pf["contrail_ef_J"].sum())
    fuel0 = float(base_pf["fuel_kg"].sum())
    net0 = float(base_net.sum())
    d_ef = float((decisions["ef_after_J"] - decisions["ef_before_J"]).sum())
    d_fuel = float((decisions["fuel_after_kg"] - decisions["fuel_before_kg"]).sum())
    d_net = float((decisions["net_after"] - decisions["net_before"]).sum())
    warm0 = float(base_pf["contrail_ef_J"].clip(lower=0).sum())
    d_warm = float(
        decisions["ef_after_J"].clip(lower=0).sum() - decisions["ef_before_J"].clip(lower=0).sum()
    )
    n_flights = int(len(base_pf))
    n_rerouted = int((decisions["chosen_offset_ft"] != 0).sum())
    pct = lambda x, ref: 100.0 * x / ref if ref else 0.0  # noqa: E731
    return {
        "n_flights": n_flights,
        "n_candidates": int(len(decisions)),
        "n_rerouted": n_rerouted,
        "share_rerouted": n_rerouted / n_flights if n_flights else 0.0,
        "contrail_ef_before_J": ef0,
        "contrail_ef_after_J": ef0 + d_ef,
        "contrail_ef_reduction_J": -d_ef,
        "contrail_ef_reduction_pct": pct(-d_ef, ef0),
        "fuel_before_kg": fuel0,
        "fuel_after_kg": fuel0 + d_fuel,
        "extra_fuel_kg": d_fuel,
        "extra_fuel_pct": pct(d_fuel, fuel0),
        "net_before_J": net0,
        "net_after_J": net0 + d_net,
        "net_change_J": d_net,
        "net_change_pct": pct(d_net, net0),
        "warming_ef_before_J": warm0,
        "warming_ef_after_J": warm0 + d_warm,
        "warming_ef_removed_J": -d_warm,
        "co2_ef_J_per_kg_co2": k_co2,
        "efficacy": efficacy,
    }
