# Implementation plan

This document describes how the demo is built, step by step, and how each step is
validated. It is written for contributors; the README is the entry point for readers.

## Goal

Quantify, for one day of European traffic, what happens to **sector load** when the
flights that create warming contrails are moved a few thousand feet up or down.

## Architecture

```
scenario (config.py)
   │
   ├─► traffic.py ──► trajectories (DataFrame)
   │                         │
   ├─► met.py ──────► ERA5 (or synthetic) weather
   │                         │
   │                 contrails.py  (pycontrails: PSFlight + CoCiP)
   │                         │
   │                 avoidance.py  (flight-level changes, climate/fuel trade-off)
   │                         │
   │                 sectors.py + C++ core (_core)  ► sector load, overloads
   │                         │
   └────────────────► so6.py (export)   report.py (HTML report)   pipeline.py / cli.py
```

Python drives the pipeline. The sector-counting kernel is written in C++ (pybind11),
with a NumPy reference implementation used for parity tests and as a fallback.

## Shared data contracts

**Trajectory table** (`pandas.DataFrame`, one row per waypoint, sorted by
`flight_id`, `time`):

| column | type | notes |
|---|---|---|
| `flight_id` | str | unique per flight |
| `time` | datetime64[ns], naive UTC | strictly increasing within a flight |
| `latitude`, `longitude` | float64 | degrees |
| `altitude_ft` | float64 | feet |
| `aircraft_type` | str | ICAO type designator supported by pycontrails' PS model |
| `origin`, `destination` | str | ICAO airport codes |
| `callsign` | str | |

**Contrail result** (`contrails.ContrailResult` dataclass):
- `per_flight`: `flight_id, fuel_kg, co2_kg, contrail_ef_J, contrail_length_m`
- `per_waypoint`: `flight_id, time, ef_J` (energy forcing attributed to the waypoint
  that formed the contrail; 0 where none).

**Sector counts** (`pandas.DataFrame`): `sector_id, hour, entries, occupancy_min`.

## Steps, owners and validation

Every step ships with tests. The default `pytest` run must be **offline and under
60 seconds in total**; tests that need the network or real ERA5 data are marked
`@pytest.mark.network` and skipped by default.

| # | Module | Content | Fast tests |
|---|---|---|---|
| 1 | `config.py`, `traffic.py` | `Scenario` dataclass (date, bbox, flight-level band, sector grid size, seed). Synthetic but realistic traffic: ~30 major European airports, weighted city pairs, hourly profile, A320/B738/A21N/B789… mix, great-circle routes with climb, cruise (FL330–390), descent, 1-minute waypoints. | determinism with seed; schema; monotone time; altitudes in range; realistic flight durations |
| 2 | `met.py` | `load_era5(scenario, cache_dir)` via `pycontrails.datalib.ecmwf.ERA5ARCO` (public Google bucket, no credentials), cropped to the scenario and cached as NetCDF. `synthetic_met(...)` builds a small analytic field with one ice-supersaturated region, for tests. | synthetic fields have the variables CoCiP needs; ISSR located where expected |
| 3 | `contrails.py` | Run `PSFlight` (fuel) and `Cocip` (contrails) on the trajectory table; return `ContrailResult`. | on synthetic weather: a flight through the ISSR forms a contrail, a flight below it does not; fuel > 0 |
| 4 | `avoidance.py` | For flights whose contrails warm, try cruise flight-level offsets (default ±2000 ft, then ±4000 ft) on the segment that formed contrails, with realistic transitions; keep the option that minimises contrail forcing + CO₂-equivalent of extra fuel. The evaluator is injected (callable), so logic is testable without CoCiP. | with a stub evaluator: picks the best option, leaves non-contrail flights untouched, respects transitions and altitude limits |
| 5 | `sectors.py`, `src/cpp/` | Grid sectors (lat/lon cells × vertical layers). Hourly entry counts and occupancy. Capacity per sector = baseline P95 hourly entries × factor (configurable). Overload comparison baseline vs avoidance. C++ kernel + NumPy reference. | hand-built trajectories with known counts; C++ == NumPy on random data; overload detection |
| 6 | `so6.py` | Export trajectories to the SO6 segment format used by NEST-family tools. | round-trip of a small flight; field formats |
| 7 | `report.py`, `pipeline.py`, `cli.py` | End-to-end run and a self-contained HTML report (map, charts, key figures). | pipeline on synthetic weather and ~20 flights runs in seconds and writes the report |
| 8 | real run | One winter day over western Europe with ERA5. Results committed under `results/`. | `@pytest.mark.network` smoke test |
| 9 | `README.md` | Client-facing explanation, method, results, limits. | — |

## Order of work

- Wave 1 (parallel): steps 1, 2, 5, 6.
- Wave 2: step 3, then step 4.
- Wave 3: step 7, then the real run (8) and the README (9).

## Known limits (to be stated in the README)

- Traffic is synthetic (realistic airports, volumes and profiles, not real flight plans).
- Sectors are a regular grid, not real ACC sectorisation; capacities are derived from
  baseline load, not declared capacities.
- Climate metric: energy forcing from CoCiP and a CO₂ equivalence; results carry the
  well-known uncertainty of contrail prediction.
