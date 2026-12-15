import numpy as np
import pandas as pd
import pytest

from atm_contrail_demo.so6 import _haversine_nm, read_so6, write_so6


def _flight(fid="7", n=8, start="2024-01-15 23:57:00"):
    times = pd.date_range(start, periods=n, freq="min")
    fl = [100, 200, 300, 350, 350, 350, 200, 100][:n]
    return pd.DataFrame({
        "flight_id": fid,
        "time": times,
        "latitude": np.linspace(48.8, 50.1, n),
        "longitude": np.linspace(2.5, -3.2, n),  # crosses to the west
        "altitude_ft": np.array(fl, float) * 100.0,
        "aircraft_type": "A320",
        "origin": "LFPG",
        "destination": "EGLL",
        "callsign": "TST123",
    })


def test_round_trip_across_midnight(tmp_path):
    traj = _flight()
    p = tmp_path / "f.so6"
    assert write_so6(traj, p) == len(traj) - 1
    back = read_so6(p)
    assert len(back) == len(traj)
    assert (back["time"].to_numpy() == traj["time"].to_numpy()).all()
    assert back["time"].iloc[-1].day == 16
    np.testing.assert_allclose(back["latitude"], traj["latitude"], atol=1e-5)
    np.testing.assert_allclose(back["longitude"], traj["longitude"], atol=1e-5)
    np.testing.assert_allclose(back["altitude_ft"], traj["altitude_ft"], atol=50)
    assert back["flight_id"].tolist() == ["7"] * len(traj)
    for col in ["aircraft_type", "origin", "destination", "callsign"]:
        assert (back[col] == traj[col]).all()


def test_field_formats(tmp_path):
    traj = _flight()
    p = tmp_path / "f.so6"
    write_so6(traj, p)
    rows = [ln.split(" ") for ln in p.read_text().splitlines()]
    assert all(len(r) == 20 for r in rows)
    first, last = rows[0], rows[-1]
    assert first[0] == "P000001_P000002"
    assert first[4] == "235700" and first[5] == "235800"
    assert first[10] == "240115" and first[11] == "240115"
    assert last[10] == "240116" and last[11] == "240116"
    assert (first[6], first[7]) == ("100", "200")
    assert first[8] == "0" and rows[3][8] == "2" and last[8] == "1"
    assert [int(r[17]) for r in rows] == list(range(1, len(rows) + 1))
    assert all(r[19] == "0" for r in rows)
    # Segment length close to haversine on the original degrees.
    for i, r in enumerate(rows):
        d = _haversine_nm(traj.latitude[i], traj.longitude[i],
                          traj.latitude[i + 1], traj.longitude[i + 1])
        assert abs(float(r[18]) - d) < 0.01
    assert 0 < float(first[18]) < 100


def test_segment_count_two_flights_and_single_point(tmp_path):
    a = _flight("1", 8)
    b = _flight("2", 5, "2024-01-15 10:00:00")
    c = _flight("3", 1)
    traj = pd.concat([a, b, c], ignore_index=True)
    p = tmp_path / "f.so6"
    assert write_so6(traj, p) == 7 + 4
    back = read_so6(p)
    assert sorted(back["flight_id"].unique()) == ["1", "2"]


def test_decimation_keeps_ends_and_level_changes(tmp_path):
    traj = _flight(n=8)
    p = tmp_path / "f.so6"
    n = write_so6(traj, p, decimate_seconds=3600)
    back = read_so6(p)
    assert n == len(back) - 1 < 7
    assert back["time"].iloc[0] == traj["time"].iloc[0]
    assert back["time"].iloc[-1] == traj["time"].iloc[-1]
    # top of climb (index 3) and start of descent (index 5) are kept
    assert set(traj["time"].iloc[[3, 5]]) <= set(back["time"])


def test_rounded_seconds_keep_endpoints_without_zero_time_legs(tmp_path):
    traj = _flight(n=5)
    traj.loc[1, "time"] = traj.time.iloc[0] + pd.Timedelta(milliseconds=200)
    traj.loc[4, "time"] = traj.time.iloc[3] + pd.Timedelta(milliseconds=200)
    path = tmp_path / "rounded.so6"
    assert write_so6(traj, path) == 2
    back = read_so6(path)
    assert (back.time.diff().dropna() > pd.Timedelta(0)).all()
    np.testing.assert_allclose(back.longitude, traj.longitude.iloc[[0, 2, 4]], atol=1e-5)
    with pytest.raises(ValueError, match="SO6 time resolution"):
        write_so6(traj.iloc[:2], path)
