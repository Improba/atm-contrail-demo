"""End-to-end test of the pipeline on synthetic weather (offline, a few seconds)."""

from __future__ import annotations

import json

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
    # A one-minute jump from the ground to cruise is outside PS's flight envelope.
    minutes = np.arange(n)
    alt = np.minimum(alt_ft, 2_000.0 * np.minimum(minutes, 60 - minutes))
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
    return run(SCENARIO, traffic=traffic, weather="synthetic", out_dir=out, progress=False)


def test_only_flights_in_the_warming_layer_move(result, traffic):
    # At night the eight FL340 flights warm. FL250 and FL360 bracket the layer.
    expected = set(traffic.groupby("flight_id").altitude_ft.max().loc[lambda h: h == 34_000].index)
    pf = result.baseline.per_flight
    assert set(pf.loc[pf.contrail_ef_J > 0, "flight_id"]) == expected
    moved = result.avoidance.decisions
    assert set(moved.flight_id) == expected
    assert (moved.chosen_offset_ft != 0).all()
    assert (moved.net_after < moved.net_before).all()
    assert (moved.ef_after_J == 0).all()
    s = result.summary
    assert s["contrails"]["n_flights_warming"] == s["avoidance"]["n_rerouted"] == 8
    assert s["avoidance"]["contrail_ef_reduction_pct"] == pytest.approx(100)


def test_exported_climate_budget(result):
    """Rebuild the reported change from per-flight physics, ignoring stored net costs."""
    d = pd.read_csv(result.out_dir / "decisions.csv")
    s = json.loads((result.out_dir / "summary.json").read_text())["avoidance"]
    delta_fuel = d.fuel_after_kg - d.fuel_before_kg
    # AGWP100 in pW m-2 yr kg-1, converted to joules per kg of CO2.
    k = 0.093e-12 * 5.101e14 * 31_557_600
    change = d.ef_after_J - d.ef_before_J + 3.16 * k * delta_fuel
    np.testing.assert_allclose(d.net_after - d.net_before, change, rtol=1e-10)
    assert s["extra_fuel_kg"] == pytest.approx(delta_fuel.sum())
    assert s["net_change_J"] == pytest.approx(change.sum())
    reference = result.baseline.per_flight
    net = reference.contrail_ef_J.sum() + 3.16 * k * reference.fuel_kg.sum()
    assert s["net_change_pct"] == pytest.approx(100 * change.sum() / net)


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
    settings = s["run_settings"]
    assert settings["light"] is False
    assert settings["max_age_hours"] == 12
    assert settings["traffic_source"] == "given"
    assert settings["versions"]["pycontrails"]
    assert settings["baseline_segments"] == 24 * 60
    # 450 hPa lies between 20,000 and 22,000 ft. Exclude the terminal waypoint.
    assert settings["baseline_segments_below_grid"] == 24 * (11 + 10)
    assert settings["humidity_scaling"]["rhi_adj"] == 1.0
    for step in ("traffic", "weather", "contrails_baseline", "avoidance", "sectors", "report"):
        assert step in s["timings_s"]
    assert "newly_overloaded" in s["sectors"]
    assert "n_rerouted" in s["avoidance"]
    assert "warming_ef_removed_J" in s["avoidance"]
    sens = s["sensitivity"]
    assert len(sens["cases"]) == 14
    assert sens["ranges"]["n_rerouted"][0] <= s["avoidance"]["n_rerouted"] <= sens["ranges"]["n_rerouted"][1]
    assert "sensitivity" in s["timings_s"]


def test_exported_minutes_balance(result):
    table = pd.read_csv(result.files["sector_comparison"])
    assert table.baseline_occupancy_min.sum() == pytest.approx(result.counts_baseline.occupancy_min.sum())
    assert table.scenario_occupancy_min.sum() == pytest.approx(result.counts_avoidance.occupancy_min.sum())
    assert table.delta_occupancy_min.sum() == pytest.approx(0, abs=1e-8)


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
    assert "Do the same moves still help?" in text
    assert "Fixed plan change (TJ)" in text
    assert "Synthetic weather" in text and "Contrail age limit of 12 hours" in text
    assert "0.0930" in text and "0.0253" in text and "0.0895" not in text
    assert "What a real network study would add" in text
    # The robustness section comes right after the key figures.
    assert text.index('id="key-figures"') < text.index('id="robustness"') < text.index('id="how-it-works"')


def test_report_without_rerouted_flights(traffic, tmp_path):
    dry = traffic[traffic.groupby("flight_id").altitude_ft.transform("max") == 25_000]
    res = run(SCENARIO, traffic=dry, weather="synthetic", out_dir=tmp_path, progress=False)
    assert res.summary["avoidance"]["n_rerouted"] == 0
    assert res.summary["avoidance"]["net_change_J"] == 0
    assert res.summary["sectors"]["newly_overloaded"] == 0
    pd.testing.assert_frame_equal(res.counts_baseline, res.counts_avoidance)
    assert pd.read_csv(tmp_path / "decisions.csv").empty
    text = (tmp_path / "report.html").read_text()
    assert 'id="kpi-rerouted"' in text
    assert 'id="how-it-works"' in text and 'id="appendix-i"' in text
    assert "none was moved" in text
    assert 'id="robustness"' in text and "no flight is moved under any" in text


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


def test_synthetic_domain_covers_generated_evening_traffic(tmp_path):
    res = run(Scenario(n_flights=100), weather="synthetic", light=True,
              out_dir=tmp_path, progress=False)
    settings = res.summary["run_settings"]
    assert settings["light"] is True and settings["max_age_hours"] == 4
    assert "Contrail age limit of 4 hours" in res.files["report"].read_text()
    assert settings["traffic_source"] == "generated"
    assert res.traffic.longitude.min() < 0
    assert res.traffic.longitude.between(*settings["longitude_deg"]).all()
    assert res.traffic.latitude.between(*settings["latitude_deg"]).all()
    assert (res.baseline.per_flight.fuel_kg > 0).all()
    assert pd.Timestamp(settings["met_end_utc"]) >= res.traffic.time.max() + pd.Timedelta(hours=4)


def test_empty_evening_is_reported_before_weather_download(traffic, tmp_path):
    morning = traffic.assign(time=traffic.time - pd.Timedelta(hours=12))
    with pytest.raises(ValueError, match="No departures"):
        run(SCENARIO, traffic=morning, light=True, out_dir=tmp_path, progress=False)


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
