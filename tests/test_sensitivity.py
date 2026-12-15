"""Tests of the sensitivity analysis with a stub contrail model (offline, fast)."""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from atm_contrail_demo.avoidance import (
    CO2_EF20_J_PER_KG_CO2,
    CO2_EF_J_PER_KG_CO2,
    plan_avoidance,
)
from atm_contrail_demo.config import Scenario
from atm_contrail_demo.pipeline import RunResult
from atm_contrail_demo.sectors import SectorGrid, capacities, compare, count_load
from atm_contrail_demo.sensitivity import (
    BUSY_CAPACITY,
    CAPACITY,
    COLUMNS,
    GEOMETRIES,
    GEOMETRY,
    METRIC,
    METRIC_CASES,
    run_sensitivity,
    score_fixed_plan,
    summarise,
)
from atm_contrail_demo.traffic import generate_traffic

SCENARIO = Scenario(n_flights=400, seed=7)


@dataclass
class StubResult:
    per_flight: pd.DataFrame
    per_waypoint: pd.DataFrame


class Stub:
    """Warming contrail between 34,500 and 36,500 ft west of 6°E.

    The EF per waypoint varies per flight over three orders of magnitude, so some
    flights are worth moving under one climate metric and not under another. Fuel per
    minute grows away from 35,500 ft, so every move costs fuel.
    """

    def __init__(self):
        self.calls = 0

    def __call__(self, t: pd.DataFrame) -> StubResult:
        self.calls += 1
        fid = t["flight_id"].to_numpy()
        codes = pd.Series(fid).map(lambda f: (zlib.crc32(str(f).encode()) % 1000) / 1000.0).to_numpy()
        scale = 10 ** (8.0 + 3.0 * codes)  # 1e8 .. 1e11 J per waypoint
        alt = t["altitude_ft"].to_numpy(dtype=float)
        hot = (alt >= 34_500) & (alt <= 36_500) & (t["longitude"].to_numpy() < 6.0)
        ef = np.where(hot, scale, 0.0)
        fuel = 40.0 * (1 + 2e-5 * np.abs(alt - 35_500.0))
        wp = pd.DataFrame({"flight_id": fid, "time": t["time"].to_numpy(), "ef_J": ef})
        g = pd.DataFrame({"flight_id": fid, "fuel_kg": fuel, "ef": ef}).groupby("flight_id", sort=False)
        pf = pd.DataFrame(
            {"fuel_kg": g["fuel_kg"].sum(), "contrail_ef_J": g["ef"].sum(),
             "contrail_length_m": g["ef"].apply(lambda e: (e > 0).sum() * 14000.0)}
        ).reset_index()
        pf["co2_kg"] = 3.16 * pf["fuel_kg"]
        return StubResult(per_flight=pf, per_waypoint=wp)


def _run_result(traffic, stub) -> RunResult:
    sc = SCENARIO
    baseline = stub(traffic)
    avoid = plan_avoidance(traffic, baseline, stub, offsets_ft=sc.offsets_ft)
    grid = SectorGrid(sc.lon_min, sc.lon_max, sc.lat_min, sc.lat_max, sc.cell_deg,
                      sc.fl_min, sc.fl_max, sc.layer_fl)
    cb, ca = count_load(traffic, grid), count_load(avoid.traj, grid)
    cap = capacities(cb, sc.capacity_percentile, sc.capacity_factor)
    comp = compare(cb, ca, cap)
    return RunResult(
        scenario=sc, traffic=traffic, baseline=baseline, avoidance=avoid, grid=grid,
        counts_baseline=cb, counts_avoidance=ca, capacity=cap, comparison=comp,
        summary={"avoidance": avoid.summary, "sectors": comp.summary},
    )


@pytest.fixture(scope="module")
def traffic():
    return generate_traffic(SCENARIO)


@pytest.fixture(scope="module")
def setup(traffic):
    stub = Stub()
    r = _run_result(traffic, stub)
    calls = stub.calls
    table = run_sensitivity(r, evaluator=stub)
    return r, table, stub.calls - calls


def _row(table, case):
    return table.set_index("case").loc[case]


def test_table_shape(setup):
    _, table, _ = setup
    assert list(table.columns) == COLUMNS
    assert (table["group"] == METRIC).sum() == 4
    assert (table["group"] == CAPACITY).sum() == 4
    assert (table["group"] == GEOMETRY).sum() == len(GEOMETRIES)
    for g in (METRIC, CAPACITY, GEOMETRY):
        assert table.loc[table["group"] == g, "main"].sum() == 1, g
    # Climate figures only on the metric rows.
    assert table.loc[table["group"] != METRIC, "n_rerouted"].isna().all()


def test_contrail_model_not_rerun(setup):
    _, _, extra_calls = setup
    assert extra_calls == 0


def test_main_case_reproduces_the_run(setup):
    r, table, _ = setup
    main = _row(table, "agwp100")
    a, sec = r.avoidance.summary, r.comparison.summary
    assert main["n_rerouted"] == a["n_rerouted"] > 0
    assert main["net_change_pct"] == pytest.approx(a["net_change_pct"])
    assert main["warming_ef_removed_J"] == pytest.approx(a["warming_ef_removed_J"])
    assert main["newly_overloaded"] == sec["newly_overloaded"]
    assert main["overloaded_baseline"] == sec["n_overloaded_sector_hours_baseline"]
    for g in (CAPACITY, GEOMETRY):
        row = table[(table["group"] == g) & table["main"]].iloc[0]
        assert row["newly_overloaded"] == sec["newly_overloaded"]
        assert row["overloaded_avoidance"] == sec["n_overloaded_sector_hours_scenario"]


def test_metric_ordering(setup):
    _, table, _ = setup
    n = table.set_index("case")["n_rerouted"]
    # Lighter CO2 moves more flights, efficacy fewer.
    assert n["agwp20"] >= n["agwp100"] >= n["agwp100_efficacy"]
    assert n["agwp20"] >= n["agwp20_efficacy"] >= n["agwp100_efficacy"]
    assert n["agwp20"] > n["agwp100_efficacy"]  # the stub spans the threshold


def test_fixed_plan_cost_cannot_beat_reoptimisation(setup):
    r, table, _ = setup
    main = _row(table, "agwp100")
    assert main.fixed_plan_net_change_J == pytest.approx(r.avoidance.summary["net_change_J"])
    assert main.fixed_plan_worse_flights == 0
    metrics = table[table.group == METRIC]
    assert (metrics.net_change_J <= metrics.fixed_plan_net_change_J + 1).all()
    assert metrics.fixed_plan_worse_flights.max() > 0
    assert table.loc[table.group != METRIC, "fixed_plan_net_change_J"].isna().all()


def test_same_move_can_reverse_sign_when_efficacy_changes():
    # Avoiding 6 GJ at a cost of 1 kg of fuel pays off at full weight only.
    moves = pd.DataFrame({
        "chosen_offset_ft": [2000],
        "ef_before_J": [6e9], "ef_after_J": [0.0],
        "fuel_before_kg": [1000.0], "fuel_after_kg": [1001.0],
    })
    main = score_fixed_plan(moves, METRIC_CASES[0])
    scaled = score_fixed_plan(moves, METRIC_CASES[2])
    assert main["fixed_plan_net_change_J"] < 0 < scaled["fixed_plan_net_change_J"]
    assert main["fixed_plan_worse_flights"] == 0
    assert scaled["fixed_plan_worse_flights"] == 1
    moves.loc[0, "fuel_after_kg"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        score_fixed_plan(moves, METRIC_CASES[0])


def test_plan_avoidance_efficacy_and_cache(traffic):
    stub = Stub()
    base = stub(traffic)
    ref = plan_avoidance(traffic, base, stub, co2_ef_J_per_kg_co2=CO2_EF20_J_PER_KG_CO2,
                         efficacy=0.42)
    calls = stub.calls
    main = plan_avoidance(traffic, base, stub)
    cached = plan_avoidance(traffic, base, None, co2_ef_J_per_kg_co2=CO2_EF20_J_PER_KG_CO2,
                            efficacy=0.42, option_results=main.option_results)
    assert stub.calls == calls + 4  # only the uncached call evaluated
    pd.testing.assert_frame_equal(cached.decisions, ref.decisions)
    pd.testing.assert_frame_equal(cached.traj, ref.traj)
    assert cached.summary["efficacy"] == 0.42
    # Net uses the case metric.
    pf = base.per_flight
    net0 = 0.42 * pf["contrail_ef_J"].sum() + CO2_EF20_J_PER_KG_CO2 * pf["co2_kg"].sum()
    assert cached.summary["net_before_J"] == pytest.approx(net0)
    with pytest.raises(ValueError, match="no evaluator"):
        plan_avoidance(traffic, base, None)


def test_warming_ef_removed_adds_up(traffic):
    stub = Stub()
    base = stub(traffic)
    res = plan_avoidance(traffic, base, stub, co2_ef_J_per_kg_co2=CO2_EF_J_PER_KG_CO2)
    after = stub(res.traj).per_flight
    pos = lambda pf: pf["contrail_ef_J"].clip(lower=0).sum()  # noqa: E731
    s = res.summary
    assert s["warming_ef_before_J"] == pytest.approx(pos(base.per_flight))
    assert s["warming_ef_after_J"] == pytest.approx(pos(after))
    assert s["warming_ef_removed_J"] == pytest.approx(pos(base.per_flight) - pos(after))
    assert s["warming_ef_removed_J"] > 0


def test_capacity_rules(setup):
    _, table, _ = setup
    c = table[table["group"] == CAPACITY].set_index("case")
    # Higher capacities, fewer overloads.
    assert (c.loc["p90x1.0", "overloaded_baseline"] >= c.loc["p95x1.1", "overloaded_baseline"]
            >= c.loc["p99x1.2", "overloaded_baseline"])
    # With the floor every sector is busy, and it can only remove overloads.
    floor = c.loc["p95x1.1_floor10"]
    assert floor["newly_overloaded_busy"] == floor["newly_overloaded"]
    assert floor["overloaded_baseline"] <= c.loc["p95x1.1", "overloaded_baseline"]
    assert (table["newly_overloaded_busy"] <= table["newly_overloaded"]).all()
    assert BUSY_CAPACITY == 10


def test_summary_ranges_json(setup):
    _, table, _ = setup
    s = summarise(table)
    json.dumps(s)  # serialisable as is
    r = s["ranges"]
    m = table[table["group"] == METRIC]
    assert r["n_rerouted"] == [m["n_rerouted"].min(), m["n_rerouted"].max()]
    assert r["net_change_pct"][0] <= r["net_change_pct"][1]
    assert len(s["cases"]) == len(table)
    assert s["cases"][-1]["n_rerouted"] is None


def test_no_candidate(traffic):
    class Dry(Stub):
        def __call__(self, t):
            res = super().__call__(t)
            res.per_flight["contrail_ef_J"] = 0.0
            res.per_waypoint["ef_J"] = 0.0
            return res

    r = _run_result(traffic, Dry())
    table = run_sensitivity(r)
    assert (table.loc[table["group"] == METRIC, "n_rerouted"] == 0).all()
    assert (table["newly_overloaded"] == 0).all()
    assert summarise(table)["ranges"]["fixed_plan_net_change_J"] == [0.0, 0.0]
    assert summarise(table)["ranges"]["net_change_pct"] == [0.0, 0.0]
