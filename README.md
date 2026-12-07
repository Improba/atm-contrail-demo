# atm-contrail-demo

**What happens to the air traffic network when flights move to avoid contrails?**

This is a **demonstrator**: it runs on synthetic traffic and simplified sectors, and its
figures are illustrative. They show the method, not operational values.

Contrails, the condensation trails behind aircraft, are estimated to warm the climate
about as much as aviation's CO₂, or more (Lee et al., 2021). Most of that warming
comes from a small share of flights that cross ice-supersaturated air. Moving those
flights a few thousand feet up or down is one of the cheapest climate measures
available to aviation, and it is now being trialled in Europe and the United States.

Research so far optimises flights **one at a time**. This demo asks the next question,
the one an air navigation network has to answer before deploying the idea: **if
hundreds of flights change level on the same day, what does it do to sector load?**

## Results: one winter day over western Europe

15 January 2024, ERA5 weather, 3,000 flights, study area 5°W–10°E, 42°N–55°N,
FL250–FL410.

| | Baseline | With contrail avoidance |
|---|---:|---:|
| Flights forming persistent contrails | 730 | |
| Flights whose contrails warm the climate | 504 | |
| Flights moved (±2,000 or ±4,000 ft) | | **243** (8 % of traffic) |
| Warming contrail forcing | 11.9 PJ | **−9.3 PJ (−78 %)** |
| Fuel burn | 6,478 t | +4.1 t (**+0.06 %**) |
| Net climate impact, contrails + CO₂ | | **−27 %**, range −13 % to −67 % (depends on the climate metric: 100- vs 20-year horizon, contrail efficacy) |
| Sector-hours over capacity | 55 | **70**, 16 of them new (3 to 50 new depending on capacity rule and sector size; most new overloads are in small, lightly loaded cells) |

**Reading:** the direction of the effect is robust: a climate gain at a small fuel
cost, with load shifted between flight levels and sectors. Its size is not: it depends
on the real sectorisation and capacities, which this demonstrator does not have.
Whatever the exact numbers, contrail avoidance cannot be planned flight by flight: it
has to be assessed at network level, with the tools used today for capacity planning
and flow management.

The full interactive report (map of moved flights, sector charts, a step-by-step
explanation of the science, and technical appendices) is in
[`results/2024-01-15/report.html`](results/2024-01-15/report.html): download it and
open it in a browser. A PDF version, readable directly on GitHub, is in
[`results/2024-01-15/report.pdf`](results/2024-01-15/report.pdf).

> These figures come from synthetic traffic and simplified sectors (see
> [Limits](#limits)). Treat them as an illustration of the method.

## How robust are these numbers?

The report includes a sensitivity analysis. Climate metric cases: AGWP100 and AGWP20,
and a contrail efficacy of 0.42 (Lee et al., 2021). Network cases: capacity rules
P90×1.0, P95×1.1, P99×1.2 and a floor of 10 entries per hour, cell sizes of 1.0, 1.5
and 2.0°, and layers of 2,000 and 4,000 ft. The ranges quoted above come from these
cases.

| Case | Flights moved | Extra fuel | Net climate change | Overloaded sector-hours | New | New, busy sectors (≥ 10/h) |
|---|---:|---:|---:|---:|---:|---:|
| **Main: AGWP100, efficacy 1** | 243 | +0.06 % | −27 % | 55 → 70 | 16 | 6 |
| AGWP20, efficacy 1 | 252 | +0.08 % | −67 % | 55 → 68 | 14 | 6 |
| AGWP100, efficacy 0.42 | 234 | +0.05 % | −13 % | 55 → 67 | 13 | 5 |
| AGWP20, efficacy 0.42 | 248 | +0.07 % | −38 % | 55 → 70 | 16 | 6 |
| Capacity P90 × 1.0 | | | | 291 → 331 | 50 | 14 |
| Capacity P99 × 1.2 | | | | 0 → 3 | 3 | 0 |
| Capacity P95 × 1.1, at least 10/h | | | | 26 → 33 | 7 | 7 |
| Sectors 1° × 2,000 ft | | | | 139 → 174 | 37 | 1 |
| Sectors 2° × 4,000 ft | | | | 53 → 59 | 7 | 0 |

In every case, avoidance removes about 78 % of the warming contrail forcing for less
than 0.1 % extra fuel, and the net climate effect is a reduction. New overloads appear
in every network definition, but their number ranges from 3 to 50: the size of the
network effect depends on real sectorisation and capacities, which this demonstrator
does not have. The full table (14 cases) is in the report and in `sensitivity.csv`.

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
   burn comes from the open Poll-Schumann aircraft performance model.
4. **Avoidance** (`avoidance.py`). For each flight whose contrail warms, the cruise
   segment that formed it is moved by ±2,000 ft or ±4,000 ft, with realistic climb and
   descent rates, within the aircraft ceiling and above FL250. All candidates are
   re-evaluated in one batch per option, and each flight keeps the option with the
   lowest total climate cost: contrail energy forcing plus the CO₂ of the fuel burnt,
   converted with the IPCC AR6 100-year absolute global warming potential of CO₂.
5. **Sector load** (`sectors.py`, `src/cpp/core.cpp`). The study area is cut into
   sectors (1.5° cells × 4,000 ft layers). A C++ kernel counts, hour by hour, the
   flights entering each sector and the minutes they spend in it. Each sector's
   capacity is set from its own baseline load (95th percentile of hourly entries
   + 10 %), and every sector-hour is compared before and after avoidance.
6. **Outputs** (`pipeline.py`, `report.py`, `so6.py`). A self-contained HTML report,
   CSV tables of decisions and sector loads, a JSON summary, and both traffic samples
   (baseline and with avoidance) in the **SO6** segment format read by network
   simulation tools, so the scenario can be replayed in a full network model.

### Why Python and C++

The pipeline is Python, the language of the atmospheric-science and data-science
ecosystem (pycontrails, xarray, pandas). The sector-load kernel is C++17 exposed
through pybind11. On the counting step itself it is about 30 times faster than the
NumPy reference implementation it is tested against (230,000 waypoints in about 2 ms).
The whole study, however, is dominated by the contrail model, so this speed-up does
not change the total run time much. The point is to show how a compute kernel slots
into a C++ simulation platform.

## Run it

Requirements: Python 3.11+ and a C++17 compiler.

```bash
git clone https://github.com/Improba/atm-contrail-demo
cd atm-contrail-demo
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python setup.py build_ext --inplace   # builds the C++ kernel (optional: NumPy fallback)

atm-contrail-demo run --light          # quick look: evening flights, ~11 h of weather
atm-contrail-demo run                  # the full day shown above
```

The first full run downloads about 40 hours of ERA5 (around 12 minutes, cached in
`data/era5/`); after that the whole study runs in about 30 seconds. `--light` keeps
the flights departing between 17:00 and 21:00 UTC (night-time contrails are the ones
that warm) and needs about a quarter of the weather. Results go to `outputs/`.

Other options: `--date YYYY-MM-DD`, `--n-flights N`, `--weather synthetic` (an
analytic test atmosphere, no download), `--out DIR`.

### Tests

```bash
pytest            # 73 tests, offline, about 5 seconds
pytest -m network # also checks a real ERA5 download
```

Every step has its own tests: traffic realism, weather variables, contrail formation
inside and outside a synthetic ice-supersaturated region, avoidance choices and
climb/descent limits, C++ against NumPy on random traffic, SO6 round trip, and the
end-to-end pipeline. The plan they follow is in [`docs/PLAN.md`](docs/PLAN.md).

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
- IPCC AR6 WG1 (2021), Chapter 7 supplementary material, Table 7.SM.7.
- Lee et al. (2021), *The contribution of global aviation to anthropogenic climate
  forcing for 2000 to 2018*, Atmos. Environ. 244, 117834.
- Hersbach et al. (2020), *The ERA5 global reanalysis*, Q. J. R. Meteorol. Soc. 146.

## About

Built by [Improba](https://github.com/Improba), with Claude as an AI pair-programmer.

Licensed under the Apache License 2.0, see [LICENSE](LICENSE).
