"""Tests of the avoidance logic with a stub evaluator (no CoCiP, no network)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from atm_contrail_demo.avoidance import (
    CO2_EF20_J_PER_KG_CO2,
    CO2_EF_J_PER_KG_CO2,
    DECISION_COLUMNS,
    plan_avoidance,
)

T0 = pd.Timestamp("2024-01-15 08:00")
EF_PER_MIN = 1e11  # J per contrail-forming waypoint (large vs. fuel penalty)
CO2_PER_FUEL = 3.16


def make_flight(fid, cruise_ft, ac_type="A320", cruise_min=80, start_min=0):
    """Climb at 2000 ft/min, level cruise, descent at 1800 ft/min, 60 s waypoints."""
    t_climb = cruise_ft / 2000.0
    t_desc = cruise_ft / 1800.0
    total = t_climb + cruise_min + t_desc
    t = np.arange(0, np.ceil(total) + 1, 1.0)
    t = np.minimum(t, total)
    alt = np.where(
        t < t_climb,
        2000.0 * t,
        np.where(t < t_climb + cruise_min, cruise_ft, cruise_ft - 1800.0 * (t - t_climb - cruise_min)),
    )
    alt = np.maximum(alt, 0.0)
    alt[-1] = 0.0
    n = len(t)
    return pd.DataFrame(
        {
            "flight_id": fid,
            "time": T0 + pd.to_timedelta(start_min + t, unit="min"),
            "latitude": np.linspace(45, 50, n),
            "longitude": np.linspace(0, 5, n),
            "altitude_ft": alt,
            "aircraft_type": ac_type,
            "origin": "LFPG",
            "destination": "EDDF",
            "callsign": f"DMO{fid}",
        }
    )


@dataclass
class StubResult:
    per_flight: pd.DataFrame
    per_waypoint: pd.DataFrame


class Stub:
    """Warming EF on waypoints inside a humid layer during a time slot.

    Fuel per minute grows away from an optimum altitude (twice as fast below it),
    so offsets cost a little fuel, and climbing is cheaper than descending.
    """

    def __init__(self, layers, opt_ft=37000.0, ef_per_min=EF_PER_MIN):
        # layers: {flight_id: (alt_lo, alt_hi, minute_from, minute_to)}
        self.layers = layers
        self.opt_ft = opt_ft
        self.ef_per_min = ef_per_min
        self.calls = []

    def __call__(self, table):
        self.calls.append(table.copy())
        ef = np.zeros(len(table))
        for fid, (lo, hi, m0, m1) in self.layers.items():
            minute = (table["time"] - T0).dt.total_seconds() / 60
            inside = (
                (table["flight_id"] == fid)
                & table["altitude_ft"].between(lo, hi)
                & minute.between(m0, m1)
            )
            ef[inside.to_numpy()] = self.ef_per_min
        d = table["altitude_ft"] - self.opt_ft
        fuel = 40.0 * (1 + np.where(d > 0, 1e-5, 2e-5) * d.abs())
        wp = pd.DataFrame({"flight_id": table["flight_id"], "time": table["time"], "ef_J": ef})
        g = pd.DataFrame({"flight_id": table["flight_id"], "fuel_kg": fuel, "ef": ef}).groupby(
            "flight_id", sort=False
        )
        pf = pd.DataFrame(
            {
                "fuel_kg": g["fuel_kg"].sum(),
                "contrail_ef_J": g["ef"].sum(),
                "contrail_length_m": g["ef"].apply(lambda e: (e > 0).sum() * 14000.0),
            }
        ).reset_index()
        pf["co2_kg"] = CO2_PER_FUEL * pf["fuel_kg"]
        return StubResult(per_flight=pf, per_waypoint=wp)


def run(traj, stub, **kw):
    baseline = stub(traj)
    stub.calls.clear()
    return plan_avoidance(traj, baseline, stub, **kw), baseline


@pytest.fixture
def scene():
    traj = pd.concat(
        [
            make_flight("A", 37000, "B738"),  # crosses the layer: candidate
            make_flight("B", 33000),  # below the layer: no contrail
            make_flight("C", 39000, "A320"),  # near ceiling
            make_flight("D", 39000, "B738"),
        ],
        ignore_index=True,
    )
    layers = {
        "A": (36000, 38000, 50, 70),
        "B": (36000, 38000, 50, 70),
        "C": (37000, 40000, 50, 70),
        "D": (37000, 42000, 50, 70),
    }
    return traj, Stub(layers)


def test_picks_best_offset_and_respects_ceiling(scene):
    traj, stub = scene
    res, _ = run(traj, stub)
    dec = res.decisions.set_index("flight_id")
    assert list(res.decisions.columns) == DECISION_COLUMNS
    assert set(dec.index) == {"A", "C", "D"}
    # A: both +-2000 clear the layer, climbing is cheaper in fuel.
    assert dec.loc["A", "chosen_offset_ft"] == 2000
    assert dec.loc["A", "ef_after_J"] == 0
    # C (A320, ceiling FL398): +2000 not allowed, -2000 (37000) is still in the
    # layer, so -4000 is the best feasible option.
    assert dec.loc["C", "chosen_offset_ft"] == -4000
    # D (B738, ceiling FL410): +2000 (41000) and -2000 still in the layer,
    # +4000 above the ceiling, -4000 clears it.
    assert dec.loc["D", "chosen_offset_ft"] == -4000
    for fid, ceiling in [("A", 41000), ("C", 39800), ("D", 41000)]:
        assert res.traj.loc[res.traj.flight_id == fid, "altitude_ft"].max() <= ceiling
    # The evaluator never saw an A320 above its ceiling.
    for table in stub.calls:
        a320 = table[table.aircraft_type == "A320"]
        assert a320.empty or a320["altitude_ft"].max() <= 39800
    assert (dec["net_after"] <= dec["net_before"]).all()


def test_floor_respected():
    traj = make_flight("L", 27000)
    stub = Stub({"L": (26000, 28000, 30, 50)}, opt_ft=27000)
    res, _ = run(traj, stub, min_fl=250)
    # Only +2000, +4000 and -2000 (FL250) are allowed; -4000 (FL230) is skipped.
    assert len(stub.calls) == 3
    cruise = (traj.altitude_ft == 27000).to_numpy()
    for t in stub.calls:
        assert t["altitude_ft"].to_numpy()[cruise].min() >= 25000
    assert res.decisions.loc[0, "chosen_offset_ft"] in (2000, -2000, 4000)


def test_keeps_baseline_when_nothing_helps():
    traj = make_flight("A", 37000)
    # Thick layer: every option still forms the same contrail, and costs fuel.
    stub = Stub({"A": (20000, 45000, 50, 70)})
    res, _ = run(traj, stub)
    d = res.decisions.iloc[0]
    assert d["chosen_offset_ft"] == 0
    assert d["ef_after_J"] == d["ef_before_J"]
    assert d["net_after"] == d["net_before"]
    pd.testing.assert_frame_equal(res.traj, traj)
    assert res.summary["n_rerouted"] == 0


def test_keeps_baseline_when_contrail_too_small():
    traj = make_flight("A", 37000)
    stub = Stub({"A": (36000, 38000, 50, 70)}, opt_ft=37000, ef_per_min=1e3)
    res, _ = run(traj, stub)
    assert res.decisions.loc[0, "chosen_offset_ft"] == 0
    pd.testing.assert_frame_equal(res.traj, traj)


@pytest.mark.parametrize("margin_J, expected_offset", [(-1, 0), (0, 0), (1, 2000)])
def test_fuel_break_even(margin_J, expected_offset):
    """Stay put at exact equality. All totals here are exactly representable in J."""
    traj = make_flight("A", 37000)
    # One warming minute. The only alternative burns 25 kg more, i.e. 79 kg CO2.
    stub = Stub({"A": (36000, 38000, 60, 60)}, ef_per_min=79e9 + margin_J)
    baseline = stub(traj)
    baseline.per_flight.loc[0, ["fuel_kg", "co2_kg"]] = [1000, 3160]

    def evaluate_option(table):
        option = stub(table)
        option.per_flight.loc[0, ["fuel_kg", "co2_kg"]] = [1025, 3239]
        return option

    result = plan_avoidance(traj, baseline, evaluate_option, offsets_ft=(2000,),
                            co2_ef_J_per_kg_co2=1e9)
    assert result.decisions.loc[0, "chosen_offset_ft"] == expected_offset
    assert result.summary["net_change_J"] == min(0, -margin_J)
    if not expected_offset:
        pd.testing.assert_frame_equal(result.traj, traj)


def test_non_candidates_untouched(scene):
    traj, stub = scene
    res, _ = run(traj, stub)
    mask = traj.flight_id == "B"
    pd.testing.assert_frame_equal(res.traj[mask], traj[mask])
    assert list(res.traj.columns) == list(traj.columns)
    assert (res.traj.dtypes == traj.dtypes).all()
    pd.testing.assert_index_equal(res.traj.index, traj.index)
    # Only altitudes change for rerouted flights; times stay identical.
    pd.testing.assert_frame_equal(
        res.traj.drop(columns="altitude_ft"), traj.drop(columns="altitude_ft")
    )
    # Non-candidates are never sent to the evaluator.
    assert all("B" not in set(t.flight_id) for t in stub.calls)


def test_transitions_respect_rates_and_window(scene):
    traj, stub = scene
    climb, descent = 1000.0, 1500.0
    res, _ = run(traj, stub, climb_rate_fpm=climb, descent_rate_fpm=descent)
    dec = res.decisions.set_index("flight_id")
    for fid in ["A", "C", "D"]:
        m = traj.flight_id == fid
        base = traj.loc[m, "altitude_ft"].to_numpy()
        new = res.traj.loc[m, "altitude_ft"].to_numpy()
        times = traj.loc[m, "time"].reset_index(drop=True)
        off = dec.loc[fid, "chosen_offset_ft"]
        delta = new - base
        rate = np.diff(delta) / (np.diff(times).astype("timedelta64[s]").astype(float) / 60)
        assert rate.max() <= climb + 1e-6
        assert rate.min() >= -descent - 1e-6
        # Full offset held over the whole avoidance window.
        w = times.between(dec.loc[fid, "window_start"], dec.loc[fid, "window_end"]).to_numpy()
        assert w.any()
        np.testing.assert_allclose(delta[w], off)
        # Changes only during the level cruise; climb and descent untouched.
        top = base.max()
        assert (delta[base < top] == 0).all()
        # Window covers the contrail-forming minutes (50-70) plus 5 min margin.
        minutes = (times - T0).dt.total_seconds() / 60
        assert minutes[w].min() <= 45 and minutes[w].max() >= 75


def test_evaluator_called_once_per_offset(scene):
    traj, stub = scene
    res, _ = run(traj, stub)
    assert len(stub.calls) == 4  # -2000, +2000, -4000, +4000
    sizes = [set(t.flight_id) for t in stub.calls]
    # +2000 and +4000 exceed the A320 ceiling for C; +4000 (43000 ft) exceeds the
    # B738 ceiling for D.
    assert sizes[0] == {"A", "C", "D"}  # -2000
    assert sizes[1] == {"A", "D"}  # +2000
    assert sizes[2] == {"A", "C", "D"}  # -4000
    assert sizes[3] == {"A"}  # +4000


def test_summary_consistent(scene):
    traj, stub = scene
    res, base = run(traj, stub)
    s, dec = res.summary, res.decisions
    assert s["n_flights"] == 4
    assert s["n_candidates"] == 3
    assert s["n_rerouted"] == (dec.chosen_offset_ft != 0).sum() == 3
    assert s["share_rerouted"] == pytest.approx(3 / 4)
    after = stub(res.traj).per_flight
    assert s["contrail_ef_before_J"] == pytest.approx(base.per_flight.contrail_ef_J.sum())
    assert s["contrail_ef_after_J"] == pytest.approx(after.contrail_ef_J.sum())
    assert s["contrail_ef_reduction_J"] == pytest.approx(
        s["contrail_ef_before_J"] - s["contrail_ef_after_J"]
    )
    assert s["contrail_ef_reduction_pct"] == pytest.approx(100.0)
    assert s["fuel_after_kg"] == pytest.approx(after.fuel_kg.sum())
    assert s["extra_fuel_kg"] == pytest.approx(s["fuel_after_kg"] - s["fuel_before_kg"])
    assert s["extra_fuel_pct"] == pytest.approx(100 * s["extra_fuel_kg"] / s["fuel_before_kg"])
    net_after = after.contrail_ef_J.sum() + CO2_EF_J_PER_KG_CO2 * after.co2_kg.sum()
    assert s["net_after_J"] == pytest.approx(net_after)
    assert s["net_change_J"] < 0


def test_co2_equivalence_constant():
    # IPCC AR6 WGI errata, Table 7.SM.7. Convert pW m-2 yr kg-1 to J kg-1.
    conversion = 1e-12 * 5.101e14 * 31_557_600
    assert CO2_EF_J_PER_KG_CO2 == pytest.approx(0.093 * conversion)
    assert CO2_EF20_J_PER_KG_CO2 == pytest.approx(0.0253 * conversion)


def test_non_parity_offset_warns():
    traj = make_flight("A", 37000)
    stub = Stub({"A": (36000, 38000, 50, 70)})
    with pytest.warns(UserWarning, match="semicircular"):
        run(traj, stub, offsets_ft=(1000,))
