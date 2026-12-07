import dataclasses

import pandas as pd
import pytest

from atm_contrail_demo.config import Scenario


def test_defaults():
    s = Scenario()
    assert s.date == "2024-01-15"
    assert (s.lon_min, s.lon_max, s.lat_min, s.lat_max) == (-5, 10, 42, 55)
    assert (s.fl_min, s.fl_max) == (250, 410)
    assert s.n_flights == 3000 and s.seed == 42
    assert s.offsets_ft == (-2000, 2000, -4000, 4000)


def test_start_end():
    s = Scenario(date="2024-03-01")
    assert s.start == pd.Timestamp("2024-03-01 00:00")
    assert s.end - s.start == pd.Timedelta(days=1)
    assert s.start.tzinfo is None


def test_frozen_and_hashable():
    s = Scenario()
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.seed = 1  # type: ignore[misc]
    assert hash(s) == hash(Scenario())
    assert dataclasses.replace(s, n_flights=10).n_flights == 10
