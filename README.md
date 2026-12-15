# atm-contrail-demo

**What happens to the air traffic network when flights move to avoid contrails?**

This is a **demonstrator**: it runs on synthetic traffic and simplified sectors, and its
figures are illustrative. They show the method, not operational values.

The planner tries small altitude changes for flights that form warming contrails.
The network model then counts how those choices redistribute traffic across
sectors and hours. A lower climate cost for individual flights can coincide with
more sector-hours above the assumed capacity.

## Reproducible offline example

Run `atm-contrail-demo run --weather synthetic --out outputs/synthetic` with the
default seed (42). This uses a prescribed humid region and a uniform wind. The
date sets the solar cycle. **The weather is synthetic, even on 15 January 2024.**

In a reference run with Python 3.12.3, pycontrails 0.66.1, NumPy 2.5.5 and
pandas 3.1.2, 255 of 3,000 flights had net warming contrails. The main plan
moved 138. Baseline sector entries totalled 24,863, increasing to 24,910.
Overloaded sector-hours went from 55 to 58. Total in-grid occupancy in each
scenario was 116,967 flight-minutes. These are checks on the calculation,
not estimates of conditions on that day.

## How to read the sensitivity analysis

The planner can keep the baseline trajectory, so **re-optimising** for each
climate metric guarantees that its modelled cost cannot increase. A second
calculation keeps the **same moves** from the main plan and scores them under
each metric. This can reveal individual decisions that increase climate cost
even when the total falls.

| Climate metric | Re-optimised change (TJ) | Same 138 moves (TJ) | Moves worse than baseline |
|---|---:|---:|---:|
| AGWP100, efficacy 1 | −507.11 | −507.11 | 0 |
| AGWP20, efficacy 1 | −505.68 | −505.36 | 0 |
| AGWP100, efficacy 0.42 | −214.44 | −214.37 | 1 |
| AGWP20, efficacy 0.42 | −212.64 | −212.63 | 0 |

Compare plans **within a row**. The baseline and both plans use the same
weights in that row. Negative changes indicate a lower modelled cost.
The four metrics combine 20- and 100-year horizons with contrail weights of
1 and 0.42. The network cases vary capacity rules and grid geometry while
holding the main traffic plan fixed. The ranges describe these choices only.
They do not quantify uncertainty in forecasts, traffic or aircraft performance.

## Archived ERA5 example, 15 January 2024

**The [original report](results/2024-01-15/report.html), [PDF](results/2024-01-15/report.pdf)
and [tables](results/2024-01-15/) preserve the run at revision `c88d91e`.**
The original fuel integral counted missing fuel flow as zero. Of 228,275 baseline
segments, 67,763 start below the 450 hPa weather grid. The archive also uses
the original CO₂ coefficients from before the IPCC correction. Its 6,478 t fuel
total and −27 % climate change should not be used as current results. A fresh
ERA5 run is required for a like-for-like replacement.

The archived plans can still be scored with different weights without
downloading weather. This reuses the saved fuel differences, so it cannot
recover missing fuel or determine what a new optimisation would choose.

```python
import pandas as pd
from atm_contrail_demo.sensitivity import METRIC_CASES, score_fixed_plan

decisions = pd.read_csv("results/2024-01-15/decisions.csv")
for metric in METRIC_CASES:
    print(metric.key, score_fixed_plan(decisions, metric))
```

Replaying the 243 saved level changes reproduces the archived entry counts and
overloads (55 baseline, 70 with avoidance, 16 new and one resolved). Three
flights reach exactly FL410, the excluded upper boundary of the grid. This
removes 76 flight-minutes from the measured volume without reducing flight time.
The hourly split also adds 20 sector-hours with occupancy but no entries, and
changes the derived capacity of sector 95 from 13 to 12 entries per hour.

## From demonstrator to network study

A real study would add:

- real flight plans, with wind;
- real sectorisation, configurations and declared capacities;
- both traffic samples (SO6 export provided) replayed in a full network simulation
  with flow-management response: regulations, delays;
- several days and seasons;
- uncertainty ranges on the climate and the capacity results.

This is the natural next step from the present demonstrator.

## How it works

```
 synthetic traffic          ERA5 weather (public, hourly, 0.25°)
 3,000 flights, 1-min            │
 4D trajectories                 │
        │                        │
        └───────► contrail model (pycontrails CoCiP + PS fuel model)
                         │   which waypoints form warming contrails?
                         ▼
                  avoidance planner
                  try FL ±2,000 / ±4,000 ft on the contrail segment,
                  keep the best climate trade-off (contrails + CO₂)
                         │
                         ▼
                  sector load (C++ kernel)
                  hourly entries per sector, before and after,
                  capacity check
                         │
                         ▼
             HTML report · CSV · SO6 trajectory export
```

1. **Traffic** (`traffic.py`). About 30 major European airports, city pairs weighted
   by size and distance, a realistic daily profile and aircraft mix, great-circle
   routes with climb, cruise at semicircular-rule levels (FL330–FL390) and descent,
   one point per minute.
2. **Weather** (`met.py`). ERA5 reanalysis read directly from the public
   [ARCO-ERA5](https://github.com/google-research/arco-era5) copy on Google Cloud (no
   account needed), cropped to the area and cached locally.
3. **Contrails** (`contrails.py`). [pycontrails](https://github.com/contrailcirrus/pycontrails)
   runs the Contrail Cirrus Prediction model (CoCiP, Schumann 2012): it checks where
   each flight meets the conditions for persistent contrails, follows each contrail
   for up to 12 hours as it drifts and spreads, and computes its **energy forcing**,
   the total energy it adds to (or removes from) the Earth system over its life. Fuel
   burn comes from the open Poll-Schumann aircraft performance model. Below the
   meteorological grid we use standard-atmosphere temperature and zero wind for
   fuel. This is an approximation for climb and descent. The pipeline rejects
   incomplete route coverage and out-of-grid cruise levels at or above FL250.
   Synthetic runs retain the prescribed humidity. ERA5 runs use model-level
   histogram matching.
4. **Avoidance** (`avoidance.py`). For each flight whose contrail warms, the cruise
   segment that formed it is moved by ±2,000 ft or ±4,000 ft, with realistic climb and
   descent rates, within the aircraft ceiling and above FL250. All candidates are
   re-evaluated in one batch per option, and each flight keeps the option with the
   lowest total climate cost: contrail energy forcing plus the CO₂ of the fuel burnt,
   converted with the 100-year absolute global warming potential of CO₂.
   We use 0.0930 and 0.0253 pW m⁻² yr kg⁻¹ for 100 and 20 years respectively,
   from the [corrected IPCC AR6 WGI Table 7.SM.7, p. 5](https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_Errata.pdf#page=5).
5. **Sector load** (`sectors.py`, `src/cpp/core.cpp`). The study area is cut into
   sectors (1.5° cells × 4,000 ft layers). A C++ kernel counts, hour by hour, the
   flights entering each sector and their occupancy. Each segment stays in
   its starting sector until the next sample. Minutes are split at hour boundaries
   without extra entries. The study band is half-open, FL250 ≤ level < FL410.
   The summary reports total in-grid flight-minutes before and after each run.
   Capacity is the 95th percentile of hourly entries over
   active baseline hours, multiplied by 1.1, rounded up and floored at one.
6. **Outputs** (`pipeline.py`, `report.py`, `so6.py`). An HTML report with online charts,
   CSV tables of decisions and sector loads, a JSON summary, and both traffic samples
   (baseline and with avoidance) in the **SO6** segment format read by network
   simulation tools. `summary.json` records the effective weather extent, age limit,
   humidity scaling, below-grid segment count and library versions. In
   `sector_comparison.csv`, occupancy is in flight-minutes and overload uses entries.
   SO6 rounds to whole seconds and flight levels. Consecutive samples rounding
   to the same second are merged to keep segment durations positive.

### Why Python and C++

The pipeline is Python, the language of the atmospheric-science and data-science
ecosystem (pycontrails, xarray, pandas). The sector-load kernel is C++17 exposed
through pybind11. A NumPy implementation supplies a fallback and a reference for
the C++ parity tests. Per-step timings in `summary.json` include data preparation.

## Run it

Requirements: Python 3.11+ and a C++17 compiler.

```bash
git clone https://github.com/Improba/atm-contrail-demo
cd atm-contrail-demo
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

atm-contrail-demo run --weather synthetic --out outputs/synthetic
atm-contrail-demo run --light --out outputs/evening
atm-contrail-demo run --out outputs/era5
```

The full run needs about 40 hours of ERA5. The public store uses global chunks,
so a cold cache can require substantial bandwidth and memory even for a small
region. Cropped fields are cached by hour in `data/era5/`. The `--light` mode
keeps departures from 17:00 inclusive to 21:00 exclusive UTC and follows
contrails for up to 4 hours instead of 12. It is an evening sample.

Other options: `--date YYYY-MM-DD`, `--n-flights N`, `--weather synthetic` (an
analytic test atmosphere, no download), `--out DIR`.

### Tests

```bash
pytest            # offline tests
pytest -m network # real ERA5 download and cache check
```

[GitHub Actions](.github/workflows/tests.yml) runs the offline suite on pull
requests and pushes to `main` with Python 3.11 and 3.12. It checks that the C++
extension loaded and also runs the NumPy fallback on 3.12. Use
`pytest --durations=5` to see timings without imposing hardware-dependent limits.

The tests cover flight profiles, contrail formation and sign, missing fuel flow,
the exact CO2 break-even point, hourly sector counts and SO6 round trips.
The synthetic end-to-end case checks which flights move and recomputes the
climate budget from the exports. A separate offline test replays the 243 saved
altitude changes against the archived sector entries. This checks the network
calculation only. The optional network test downloads two ERA5 hours, verifies
cache reuse and evaluates a short cruise. Neither test validates the archived
full-day climate estimate.

## Limits

- **Traffic is synthetic**: realistic airports, volumes, profiles and aircraft, but
  not real flight plans, and no wind in the trajectories.
- **Sectors are a regular grid** with capacities derived from baseline load, not real
  sectorisation and declared capacities. Traffic outside the study area is simulated
  for contrails but not counted in sectors.
- **Vertical moves only**, with unchanged timings; no lateral rerouting, no ATC
  conflict resolution, no flow management response to the new overloads.
- **Contrail science is uncertain**: contrail energy forcing is uncertain by a factor
  of about two, ERA5 humidity needs statistical correction (applied here), and the
  choice of climate metric matters. With a 20-year horizon instead of 100, CO₂ weighs
  less and more flights would be moved. Some chosen options produce cooling contrails;
  the planner minimises total climate cost and does not exclude them.
- One day, one area: a demonstrator, not a study.

## References

- Schumann (2012), *A contrail cirrus prediction model*, Geosci. Model Dev. 5, 543–580.
- Teoh et al. (2020), *Mitigating the climate forcing of aircraft contrails by small-scale
  diversions and technology adoption*, Environ. Sci. Technol. 54, 2941–2950.
- Teoh et al. (2024), *Global aviation contrail climate effects from 2019 to 2021*,
  Atmos. Chem. Phys. 24, 6071–6093.
- Borella et al. (2024), *The importance of an informed choice of CO₂-equivalence
  metrics for contrail avoidance*, Atmos. Chem. Phys. 24, 9401–9417.
- Smretschnig et al. (2026), *Can we achieve significant climate mitigation by
  optimising only for contrails?*, JECATS preprint jecats-2026-13.
- IPCC AR6 WGI (2021), Chapter 7 supplementary material, Table 7.SM.7,
  [errata dated 7 October 2025](https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_Errata.pdf#page=5).
- Lee et al. (2021), *The contribution of global aviation to anthropogenic climate
  forcing for 2000 to 2018*, Atmos. Environ. 244, 117834.
- Hersbach et al. (2020), *The ERA5 global reanalysis*, Q. J. R. Meteorol. Soc. 146.

## About

Built by [Improba](https://github.com/Improba), with Claude as an AI pair-programmer.

Licensed under the Apache License 2.0, see [LICENSE](LICENSE).
