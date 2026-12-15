"""How robust are the headline figures? Re-decide and re-count from an existing run.

Two families of cases are computed from a finished :class:`~.pipeline.RunResult`:

**Climate metric** (changes which flights are moved). The avoidance decision weighs
contrail energy forcing (EF) against the CO2 of the extra fuel. Four rules are tried:

- ``AGWP100``: CO2 over 100 years, contrail EF counted fully (the main case);
- ``AGWP20``: CO2 over 20 years (IPCC AR6 Table 7.SM.7, corrected in the 2025
  errata), so CO2 weighs about 3.7 times less;
- ``AGWP100 + efficacy 0.42``: contrail EF scaled by 0.42 (effective / plain
  radiative forcing of contrail cirrus, Lee et al., 2021), in the decision and in the
  net total, CO2 still over 100 years;
- ``AGWP20 + efficacy 0.42``: both alternative choices together.

The four cases bracket the two choices that matter most: the 20-year horizon favours
avoidance, the efficacy works against it.

The candidate flights and their options are identical in every case: only the rule
that picks an option changes. The per-flight results of the options, computed once by
the main run (:attr:`~.avoidance.AvoidanceResult.option_results`), are reused, so the
contrail model is not run again.

Each metric also scores the **fixed main plan** against the unchanged baseline.
This tests whether the same decisions still help after the weights change.
Re-optimising alone guarantees a non-positive change in the objective.

**Network** (changes how the same moved traffic is judged). For the decision of the
main case: capacity rules (baseline P90 x 1.0, P95 x 1.1, P99 x 1.2, and P95 x 1.1
with a floor of 10 entries/h) and sector geometries (cells of 1.0, 1.5 and 2.0 degrees,
layers of 20 and 40 FL). For each, overloaded sector-hours with and without
avoidance, the newly overloaded ones, and the newly overloaded ones in "busy" sectors
(capacity of at least 10 entries/h), where an overload is more than one extra flight
in a quiet cell.

Every figure is in one table (:func:`run_sensitivity`) and condensed into ranges for
the summary and the report (:func:`summarise`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .avoidance import (
    CO2_EF20_J_PER_KG_CO2,
    CO2_EF_J_PER_KG_CO2,
    CONTRAIL_EFFICACY_LEE2021,
    plan_avoidance,
)
from .contrails import CO2_PER_KG_FUEL
from .sectors import SectorGrid, capacities, compare, count_load

#: Capacity of a "busy" sector (entries per hour) and floor of the floor rule.
BUSY_CAPACITY = 10

METRIC = "climate metric"
CAPACITY = "capacity rule"
GEOMETRY = "sector geometry"


@dataclass(frozen=True)
class MetricCase:
    key: str
    label: str
    co2_ef_J_per_kg_co2: float
    efficacy: float


@dataclass(frozen=True)
class CapacityRule:
    key: str
    label: str
    percentile: float
    factor: float
    floor: int = 1


METRIC_CASES: tuple[MetricCase, ...] = (
    MetricCase("agwp100", "AGWP100, efficacy 1 (main)", CO2_EF_J_PER_KG_CO2, 1.0),
    MetricCase("agwp20", "AGWP20, efficacy 1", CO2_EF20_J_PER_KG_CO2, 1.0),
    MetricCase(
        "agwp100_efficacy", "AGWP100, efficacy 0.42", CO2_EF_J_PER_KG_CO2, CONTRAIL_EFFICACY_LEE2021
    ),
    MetricCase(
        "agwp20_efficacy", "AGWP20, efficacy 0.42", CO2_EF20_J_PER_KG_CO2, CONTRAIL_EFFICACY_LEE2021
    ),
)

CAPACITY_RULES: tuple[CapacityRule, ...] = (
    CapacityRule("p90x1.0", "P90 × 1.0", 90.0, 1.0),
    CapacityRule("p95x1.1", "P95 × 1.1", 95.0, 1.1),
    CapacityRule("p99x1.2", "P99 × 1.2", 99.0, 1.2),
    CapacityRule("p95x1.1_floor10", f"P95 × 1.1, at least {BUSY_CAPACITY}/h", 95.0, 1.1, BUSY_CAPACITY),
)

#: (cell size in degrees, layer thickness in FL).
GEOMETRIES: tuple[tuple[float, int], ...] = (
    (1.0, 20), (1.0, 40), (1.5, 20), (1.5, 40), (2.0, 20), (2.0, 40),
)  # fmt: skip

COLUMNS = [
    "group", "case", "label", "main",
    "n_rerouted", "warming_ef_removed_J", "extra_fuel_pct", "net_change_pct",
    "overloaded_baseline", "overloaded_avoidance", "newly_overloaded", "newly_overloaded_busy",
    "net_change_J", "fixed_plan_net_change_J", "fixed_plan_worse_flights",
]  # fmt: skip


def score_fixed_plan(decisions: pd.DataFrame, case: MetricCase) -> dict:
    """Reprice the saved moves without changing their trajectories or rerunning CoCiP.

    Only the differences are needed. Flights left unchanged contribute zero.
    A positive difference means that the move costs more than flying the baseline.
    """
    if decisions["chosen_offset_ft"].isna().any():
        raise ValueError("Missing chosen offset in decisions")
    moved = decisions.loc[decisions["chosen_offset_ft"] != 0]
    delta_ef = moved["ef_after_J"] - moved["ef_before_J"]
    delta_co2 = CO2_PER_KG_FUEL * (moved["fuel_after_kg"] - moved["fuel_before_kg"])
    delta = case.efficacy * delta_ef + case.co2_ef_J_per_kg_co2 * delta_co2
    if not np.isfinite(delta.to_numpy(dtype=float)).all():
        raise ValueError("Incomplete or non-finite fixed-plan inputs")
    return {
        "fixed_plan_net_change_J": float(delta.sum()),
        "fixed_plan_worse_flights": int((delta > 0).sum()),
    }


def _network(counts_b: pd.DataFrame, counts_a: pd.DataFrame, rule: CapacityRule) -> dict:
    cap = capacities(counts_b, percentile=rule.percentile, factor=rule.factor)
    cap = cap.clip(lower=rule.floor)
    t = compare(counts_b, counts_a, cap, default_capacity=rule.floor).table
    busy = t["capacity"] >= BUSY_CAPACITY
    return {
        "overloaded_baseline": int(t["baseline_overload"].sum()),
        "overloaded_avoidance": int(t["scenario_overload"].sum()),
        "newly_overloaded": int(t["newly_overloaded"].sum()),
        "newly_overloaded_busy": int((t["newly_overloaded"] & busy).sum()),
    }


def _main_rule(scenario) -> CapacityRule:
    return CapacityRule(
        "main", "main", scenario.capacity_percentile, scenario.capacity_factor
    )


def run_sensitivity(run_result, met=None, rad=None, *, evaluator=None) -> pd.DataFrame:
    """Sensitivity table of ``run_result`` (one row per case, columns :data:`COLUMNS`).

    The option results cached by the main run are reused. If the cache is missing
    (an :class:`~.avoidance.AvoidanceResult` built elsewhere), options are evaluated
    again with ``evaluator`` or, failing that, with CoCiP on ``met`` and ``rad``.
    Climate figures are empty (NaN) on the network rows, which all use the main
    decision. Energies in J, percentages in %.
    """
    r = run_result
    sc = r.scenario
    avoid = r.avoidance
    cache = avoid.option_results
    if evaluator is None and met is not None and rad is not None:
        from . import contrails

        evaluator = lambda t: contrails.evaluate(t, met, rad)  # noqa: E731
    main_rule = _main_rule(sc)

    rows: list[dict] = []
    for case in METRIC_CASES:
        res = plan_avoidance(
            r.traffic,
            r.baseline,
            evaluator,
            offsets_ft=sc.offsets_ft,
            co2_ef_J_per_kg_co2=case.co2_ef_J_per_kg_co2,
            efficacy=case.efficacy,
            option_results=cache,
        )
        cache = {**res.option_results, **cache}
        a = res.summary
        if res.decisions["chosen_offset_ft"].equals(avoid.decisions["chosen_offset_ft"]):
            counts_a = r.counts_avoidance
        else:
            counts_a = count_load(res.traj, r.grid)
        rows.append(
            {
                "group": METRIC,
                "case": case.key,
                "label": case.label,
                "main": case.key == "agwp100",
                "n_rerouted": a["n_rerouted"],
                "warming_ef_removed_J": a["warming_ef_removed_J"],
                "extra_fuel_pct": a["extra_fuel_pct"],
                "net_change_pct": a["net_change_pct"],
                "net_change_J": a["net_change_J"],
                **score_fixed_plan(avoid.decisions, case),
                **_network(r.counts_baseline, counts_a, main_rule),
            }
        )

    for rule in CAPACITY_RULES:
        is_main = (rule.percentile, rule.factor, rule.floor) == (
            main_rule.percentile, main_rule.factor, 1,
        )
        rows.append(
            {
                "group": CAPACITY,
                "case": rule.key,
                "label": rule.label + (" (main)" if is_main else ""),
                "main": is_main,
                **_network(r.counts_baseline, r.counts_avoidance, rule),
            }
        )

    for cell, layer in GEOMETRIES:
        is_main = np.isclose(cell, sc.cell_deg) and layer == sc.layer_fl
        if is_main:
            cb, ca = r.counts_baseline, r.counts_avoidance
        else:
            grid = replace(r.grid, cell_deg=cell, layer_fl=layer)
            cb, ca = count_load(r.traffic, grid), count_load(avoid.traj, grid)
        rows.append(
            {
                "group": GEOMETRY,
                "case": f"cell{cell:g}_layer{layer}",
                "label": f"{cell:g}° cells, {layer} FL layers" + (" (main)" if is_main else ""),
                "main": bool(is_main),
                **_network(cb, ca, main_rule),
            }
        )
    return pd.DataFrame.from_records(rows, columns=COLUMNS)


def _range(s: pd.Series) -> list[float]:
    s = s.dropna()
    return [float(s.min()), float(s.max())] if len(s) else [0.0, 0.0]


def summarise(table: pd.DataFrame) -> dict:
    """Ranges of the headline figures, and the whole table as records."""
    m = table[table["group"] == METRIC]
    c = table[table["group"] == CAPACITY]
    g = table[table["group"] == GEOMETRY]
    net = table[table["group"] != METRIC]
    records = table.astype(object).where(table.notna(), None).to_dict("records")
    return {
        "ranges": {
            "n_rerouted": _range(m["n_rerouted"]),
            "warming_ef_removed_J": _range(m["warming_ef_removed_J"]),
            "extra_fuel_pct": _range(m["extra_fuel_pct"]),
            "net_change_pct": _range(m["net_change_pct"]),
            "fixed_plan_net_change_J": _range(m["fixed_plan_net_change_J"]),
            "fixed_plan_worse_flights": _range(m["fixed_plan_worse_flights"]),
            "newly_overloaded_metric": _range(m["newly_overloaded"]),
            "newly_overloaded_capacity": _range(c["newly_overloaded"]),
            "newly_overloaded_geometry": _range(g["newly_overloaded"]),
            "newly_overloaded_network": _range(net["newly_overloaded"]),
            "newly_overloaded_busy_network": _range(net["newly_overloaded_busy"]),
            "newly_overloaded_busy_all": _range(table["newly_overloaded_busy"]),
        },
        "busy_capacity": BUSY_CAPACITY,
        "cases": records,
    }
