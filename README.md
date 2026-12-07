# atm-contrail-demo

Contrail avoidance looks promising for aviation's climate impact: a small share of
flights creates most of the warming from persistent contrails, and moving them a
few thousand feet up or down can avoid it. Most studies optimise flights one by one.
This demo asks the next question: **what happens to the air traffic network when
many flights move at once?**

## Pipeline

1. **Scope**: one day of traffic over a European area, with sectors simplified into a grid.
2. **Baseline**: 4D trajectories, then contrail formation and climate forcing with
   [pycontrails](https://github.com/contrailcirrus/pycontrails) (CoCiP) on ERA5 weather.
3. **Avoidance**: for the flights that cause warming contrails, try flight-level changes
   and keep the best climate/fuel trade-off.
4. **Network impact**: sector load before and after, overloads, and flights affected.
5. **Outputs**: interactive report, and trajectories exported to SO6 for network
   simulation tools.

## Status

Work in progress. Nothing here is operational guidance.

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## License

Apache License 2.0, see [LICENSE](LICENSE).
