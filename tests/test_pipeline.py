"""End-to-end test of the pipeline on synthetic weather (offline, a few seconds)."""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import pytest

from atm_contrail_demo.config import Scenario
from atm_contrail_demo.pipeline import run, weather_window
from atm_contrail_demo.traffic import generate_traffic

SCENARIO = Scenario(
    date="2024-01-15", lon_min=0.0, lon_max=16.0, lat_min=44.0, lat_max=56.0,
    n_flights=24, cell_deg=2.0,
)


def _flight(fid: str, alt_ft: float, start: str, lat: float) -> pd.DataFrame:
    """One-hour eastbound flight along a parallel, crossing the synthetic ISSR."""
    n = 61
    alt = np.full(n, alt_ft)
    alt[0] = alt[-1] = 0.0
    return pd.DataFrame(
        {
            "flight_id": fid,
            "time": pd.date_range(start, periods=n, freq="1min"),
            "latitude": np.full(n, lat),
            "longitude": np.linspace(4.0, 16.0, n),
            "altitude_ft": alt,
            "aircraft_type": "A320",
            "origin": "AAAA",
            "destination": "BBBB",
            "callsign": fid.upper(),
        }
    )


@pytest.fixture(scope="module")
def traffic() -> pd.DataFrame:
    flights = []
    for i in range(24):
        alt = (34_000.0, 36_000.0, 25_000.0)[i % 3]  # the 25,000 ft flights stay dry
        start = pd.Timestamp("2024-01-15 19:30") + pd.Timedelta(minutes=10 * (i % 6))
        flights.append(_flight(f"F{i:02d}", alt, str(start), 48.5 + 0.2 * (i % 8)))
    return pd.concat(flights, ignore_index=True)


@pytest.fixture(scope="module")
def result(traffic, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    tic = time.perf_counter()
    res = run(SCENARIO, traffic=traffic, weather="synthetic", out_dir=out, progress=False)
    res.elapsed = time.perf_counter() - tic
    return res


def test_runs_fast(result):
    assert result.elapsed < 15


def test_some_flight_is_rerouted(result):
    s = result.summary
    assert s["contrails"]["n_flights_warming"] >= 1
    assert s["avoidance"]["n_rerouted"] >= 1
    assert s["avoidance"]["contrail_ef_reduction_pct"] > 0


def test_output_files(result):
    for name in ("summary.json", "decisions.csv", "sector_comparison.csv",
                 "baseline.so6", "avoidance.so6", "report.html", "sensitivity.csv"):
        assert (result.out_dir / name).stat().st_size > 0


def test_summary_keys(result):
    s = json.loads((result.out_dir / "summary.json").read_text())
    for key in ("scenario", "weather", "backend", "n_flights", "contrails", "avoidance",
                "sectors", "timings_s"):
        assert key in s
    assert s["n_flights"] == 24
    assert s["weather"] == "synthetic"
    for step in ("traffic", "weather", "contrails_baseline", "avoidance", "sectors", "report"):
        assert step in s["timings_s"]
    assert "newly_overloaded" in s["sectors"]
    assert "n_rerouted" in s["avoidance"]
    assert "warming_ef_removed_J" in s["avoidance"]
    sens = s["sensitivity"]
    assert len(sens["cases"]) == 14
    assert sens["ranges"]["n_rerouted"][0] <= s["avoidance"]["n_rerouted"] <= sens["ranges"]["n_rerouted"][1]
    assert "sensitivity" in s["timings_s"]


def test_report_contains_key_figures(result):
    text = (result.out_dir / "report.html").read_text()
    for tid in ("kpi-flights", "kpi-warming", "kpi-rerouted", "kpi-ef-reduction", "kpi-fuel",
                "kpi-net", "kpi-overload-baseline", "kpi-overload-avoidance",
                "kpi-newly-overloaded"):
        assert f'id="{tid}"' in text
    assert "Method and limits" in text
    assert 'id="robustness"' in text and "How robust are these numbers?" in text
    assert "figures are illustrative, the method is the point" in text
    assert "warming contrail forcing removed" in text
    assert "What a real network study would add" in text
    # The robustness section comes right after the key figures.
    assert text.index('id="key-figures"') < text.index('id="robustness"') < text.index('id="how-it-works"')


def test_report_without_rerouted_flights(traffic, tmp_path):
    dry = traffic[traffic["altitude_ft"].isin([0.0, 25_000.0])]
    res = run(SCENARIO, traffic=dry, weather="synthetic", out_dir=tmp_path, progress=False)
    assert res.summary["avoidance"]["n_rerouted"] == 0
    assert 'id="kpi-rerouted"' in (tmp_path / "report.html").read_text()


def test_default_scenario_weather_window():
    bbox, end = weather_window(generate_traffic(Scenario()))
    assert bbox == (-10.0, 18.0, 38.0, 61.0)
    assert end == pd.Timestamp("2024-01-16 02:00")


def test_light_keeps_evening_departures_only():
    from atm_contrail_demo.config import Scenario
    from atm_contrail_demo.pipeline import LIGHT_DEPARTURES, _evening_only
    from atm_contrail_demo.traffic import generate_traffic

    traffic = generate_traffic(Scenario(n_flights=300))
    light = _evening_only(traffic)
    first = light.groupby("flight_id")["time"].min()
    assert 0 < light["flight_id"].nunique() < traffic["flight_id"].nunique()
    assert first.dt.hour.between(LIGHT_DEPARTURES[0], LIGHT_DEPARTURES[1] - 1).all()


def test_report_sections_and_appendices(result):
    from atm_contrail_demo.report_text import APPENDICES, SECTIONS

    text = (result.out_dir / "report.html").read_text()
    assert 'id="toc"' in text
    for anchor, _ in SECTIONS + APPENDICES:
        assert f'id="{anchor}"' in text, anchor
        assert f'href="#{anchor}"' in text, anchor
    assert [a for a, _ in APPENDICES] == [f"appendix-{c}" for c in "abcdefghi"]
    assert text.count("<svg") >= 6  # logo + five diagrams
    assert "How it works" in text and "Schmidt–Appleman" in text
    # Every in-page link points to an existing anchor.
    import re

    ids = set(re.findall(r'id="([^"]+)"', text))
    for target in re.findall(r'href="#([^"]+)"', text):
        assert target in ids, target


def test_report_text_without_rerouted_flights(traffic, tmp_path):
    dry = traffic[traffic["altitude_ft"].isin([0.0, 25_000.0])]
    run(SCENARIO, traffic=dry, weather="synthetic", out_dir=tmp_path, progress=False)
    text = (tmp_path / "report.html").read_text()
    assert 'id="how-it-works"' in text and 'id="appendix-i"' in text
    assert "none was moved" in text
    assert 'id="robustness"' in text and "no flight is moved under any" in text
