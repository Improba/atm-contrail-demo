"""Scenario configuration shared by every step of the pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Scenario:
    """All user-facing parameters of one simulated day.

    The dataclass is frozen so a scenario can be shared safely between modules
    and used as a cache key.
    """

    # Day to simulate (ISO format, UTC).
    date: str = "2024-01-15"

    # Geographic window of the study (degrees).
    lon_min: float = -5.0
    lon_max: float = 10.0
    lat_min: float = 42.0
    lat_max: float = 55.0

    # Vertical band covered by the sectors (flight levels, FL = hundreds of feet).
    fl_min: int = 250
    fl_max: int = 410

    # Sector grid: horizontal cell size (degrees) and layer thickness (FL).
    cell_deg: float = 1.5
    layer_fl: int = 40

    # Synthetic traffic.
    n_flights: int = 3000
    seed: int = 42

    # Sector capacity = baseline hourly-entries percentile x capacity_factor.
    capacity_factor: float = 1.1
    capacity_percentile: float = 95.0

    # Cruise altitude offsets tried by the avoidance step, in order (feet).
    offsets_ft: tuple[int, ...] = (-2000, 2000, -4000, 4000)

    @property
    def start(self) -> pd.Timestamp:
        """Start of the simulated day (naive UTC)."""
        return pd.Timestamp(self.date).normalize()

    @property
    def end(self) -> pd.Timestamp:
        """End of the simulated day (naive UTC, exclusive)."""
        return self.start + pd.Timedelta(days=1)

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """Bounding box as (lon_min, lat_min, lon_max, lat_max)."""
        return (self.lon_min, self.lat_min, self.lon_max, self.lat_max)
