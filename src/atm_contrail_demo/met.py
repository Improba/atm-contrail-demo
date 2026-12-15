"""Weather inputs for the contrail model.

Two sources of weather are provided, both returning the ``(met, rad)`` pair of
:class:`pycontrails.MetDataset` objects that :class:`pycontrails.models.cocip.Cocip`
expects:

- :func:`load_era5` reads ERA5 reanalysis from the public ARCO-ERA5 archive on Google
  Cloud Storage (no credentials needed), crops it to the area of interest and caches
  the result as NetCDF so that later runs are instant.
- :func:`synthetic_met` builds a tiny analytic field with a single ice-supersaturated
  region (ISSR). It is shaped exactly like ERA5 (same variable names, units and
  metadata), so the rest of the pipeline can be tested offline and in seconds.

``met`` holds pressure-level fields (temperature, specific humidity, winds, vertical
velocity, cloud ice), ``rad`` holds top-of-atmosphere radiation (net solar and net
thermal, accumulated over the previous hour, as in ERA5).
"""

from __future__ import annotations

import hashlib
import logging
import time as _time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pycontrails import MetDataset
from pycontrails.models.humidity_scaling import (
    ConstantHumidityScaling,
    HistogramMatching,
    HumidityScaling,
)
from pycontrails.physics import geo, thermo

logger = logging.getLogger(__name__)

#: Pressure levels [hPa] covering roughly FL250 (~376 hPa) to FL450 (~148 hPa), plus
#: one level below FL250 so that sinking contrails and the CoCiP vertical buffer stay
#: inside the data. These are the standard ERA5 pressure levels in that range.
DEFAULT_PRESSURE_LEVELS_HPA: tuple[float, ...] = (
    150.0, 175.0, 200.0, 225.0, 250.0, 300.0, 350.0, 400.0, 450.0,
)

#: Horizontal margin [deg] added around the area of interest. Contrails drift with
#: the wind (jet-stream speeds reach 50+ m/s, i.e. several degrees in a few hours).
DEFAULT_MARGIN_DEG = 5.0

#: Time padding before the first flight.
DEFAULT_PAD_BEFORE = pd.Timedelta(hours=1)

#: Time padding after the last flight. CoCiP follows each contrail for up to
#: ``max_age`` (20 h by default) and simply stops a contrail when it leaves the
#: weather data. Most of the energy forcing of a contrail is realised within its first
#: hours; 12 h captures the bulk of it while keeping one day of weather affordable.
#: Pair it with ``Cocip(max_age=np.timedelta64(12, "h"))``.
DEFAULT_PAD_AFTER = pd.Timedelta(hours=12)

# Variable names as they appear in the ERA5 data sets (and in pycontrails).
MET_VARIABLES = (
    "air_temperature",
    "specific_humidity",
    "eastward_wind",
    "northward_wind",
    "lagrangian_tendency_of_air_pressure",
    "specific_cloud_ice_water_content",
)
RAD_VARIABLES = ("top_net_solar_radiation", "top_net_thermal_radiation")

_ERA5_ATTRS = {"provider": "ECMWF", "dataset": "ERA5", "product": "reanalysis"}

BBox = tuple[float, float, float, float]  # (lon_min, lon_max, lat_min, lat_max)


def default_humidity_scaling(met: MetDataset | None = None) -> HumidityScaling:
    """Correct ERA5 humidity and preserve the prescribed synthetic humidity.

    ERA5 underestimates ice supersaturation in the upper troposphere. pycontrails
    corrects this by matching the ERA5 relative-humidity-over-ice distribution to
    in-flight IAGOS measurements (pycontrails ``HistogramMatching``; the papers by
    Teoh et al. 2022/2024 use a related parametric correction). ARCO-ERA5 is interpolated from
    ERA5 *model* levels, hence ``level_type="model"``.

    Pass the result to ``Cocip(..., humidity_scaling=default_humidity_scaling())``.
    """
    if met is not None and met.data.attrs.get("synthetic"):
        # Use the identity transform. The analytic field has ERA5 metadata for
        # radiation processing, but has no ERA5 humidity bias.
        return ConstantHumidityScaling(rhi_adj=1.0)
    return HistogramMatching(level_type="model")


# ---------------------------------------------------------------------------
# ERA5 (ARCO, Google Cloud public bucket)
# ---------------------------------------------------------------------------


def load_era5(
    start: pd.Timestamp,
    end: pd.Timestamp,
    bbox: BBox,
    cache_dir: str | Path,
    pressure_levels: tuple[float, ...] | list[float] | None = None,
    *,
    margin_deg: float = DEFAULT_MARGIN_DEG,
    pad_before: pd.Timedelta = DEFAULT_PAD_BEFORE,
    pad_after: pd.Timedelta = DEFAULT_PAD_AFTER,
) -> tuple[MetDataset, MetDataset]:
    """Load ERA5 weather for CoCiP over an area and a time window.

    Parameters
    ----------
    start, end
        First and last flight time (naive UTC). The weather window is
        ``[start - pad_before, end + pad_after]``, rounded out to whole hours.
    bbox
        Area of interest ``(lon_min, lon_max, lat_min, lat_max)`` in degrees. A margin
        of ``margin_deg`` is added on every side.
    cache_dir
        Directory for the cropped NetCDF files. A second call with the same arguments
        reads from there and does not touch the network.
    pressure_levels
        Pressure levels [hPa]. Defaults to :data:`DEFAULT_PRESSURE_LEVELS_HPA`.

    Returns
    -------
    met, rad
        Pressure-level and radiation data, ready for
        ``Cocip(met, rad, humidity_scaling=default_humidity_scaling(), ...)``.

    Notes
    -----
    ARCO-ERA5 is stored as global fields, so every hour is downloaded globally and then
    cropped. Hours are processed one at a time to keep memory bounded (about 2.5 GB
    peak), and each cropped hour is cached on its own so an interrupted download
    resumes where it stopped. Expect roughly 40 s per hour of weather on a good
    connection, i.e. about 25 minutes for one day of traffic with the default padding.
    """
    levels = tuple(float(p) for p in (pressure_levels or DEFAULT_PRESSURE_LEVELS_HPA))
    lon_min, lon_max, lat_min, lat_max = bbox
    crop = (
        max(lon_min - margin_deg, -180.0),
        min(lon_max + margin_deg, 180.0),
        max(lat_min - margin_deg, -90.0),
        min(lat_max + margin_deg, 90.0),
    )
    t0 = (pd.Timestamp(start) - pad_before).floor("h")
    t1 = (pd.Timestamp(end) + pad_after).ceil("h")
    times = pd.date_range(t0, t1, freq="h")

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    met_hours = [_cached_hour(t, crop, levels, cache, single_level=False) for t in times]
    rad_hours = [_cached_hour(t, crop, (-1.0,), cache, single_level=True) for t in times]

    met = MetDataset(xr.concat(met_hours, dim="time"), **_ERA5_ATTRS)
    rad = MetDataset(xr.concat(rad_hours, dim="time"), **_ERA5_ATTRS)
    return met, rad


def _cached_hour(
    t: pd.Timestamp,
    crop: BBox,
    levels: tuple[float, ...],
    cache: Path,
    *,
    single_level: bool,
) -> xr.Dataset:
    """Return one cropped hour of ERA5, downloading it if it is not cached yet."""
    kind = "rad" if single_level else "met"
    key = f"{kind}|{t:%Y%m%d%H}|{crop}|{levels}"
    digest = hashlib.md5(key.encode()).hexdigest()[:12]
    path = cache / f"era5-{kind}-{t:%Y%m%d%H}-{digest}.nc"

    if not path.exists():
        tic = _time.perf_counter()
        ds = _download_hour(t, crop, levels, single_level=single_level)
        tmp = path.with_suffix(".nc.tmp")
        ds.to_netcdf(tmp)
        tmp.rename(path)  # atomic: a half-written file is never mistaken for a cache hit
        logger.info("ERA5 %s %s cached in %.0f s", kind, t, _time.perf_counter() - tic)

    with xr.open_dataset(path) as ds:
        return ds.load()


def _download_hour(
    t: pd.Timestamp,
    crop: BBox,
    levels: tuple[float, ...],
    *,
    single_level: bool,
) -> xr.Dataset:
    """Download one hour of ARCO-ERA5 and crop it to ``crop``."""
    # Imported lazily: the module (and the offline tests) must not need gcsfs/zarr.
    from pycontrails.datalib.ecmwf import ERA5ARCO

    source = ERA5ARCO(
        time=t.to_pydatetime(),
        variables=RAD_VARIABLES if single_level else MET_VARIABLES,
        pressure_levels=-1 if single_level else list(levels),
        cachestore=None,  # lazy (dask) data: we crop before anything is computed
    )
    ds = source.open_metdataset().data

    lon_min, lon_max, lat_min, lat_max = crop
    ds = ds.sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_min, lat_max))
    ds = ds.load()
    ds.attrs.update(_ERA5_ATTRS)
    return ds


# ---------------------------------------------------------------------------
# Synthetic weather for tests
# ---------------------------------------------------------------------------

#: Ice-supersaturated region of :func:`synthetic_met`, ``(lon_min, lon_max, lat_min,
#: lat_max)`` in degrees. Relative humidity over ice is :data:`ISSR_RHI` inside the
#: box and between :data:`ISSR_PRESSURE_RANGE_HPA`, and :data:`DRY_RHI` elsewhere
#: (with a linear transition over one grid cell, as seen by the interpolator).
ISSR_BBOX: BBox = (8.0, 12.0, 48.0, 52.0)

#: Pressure range [hPa] of the ISSR (inclusive). 250-300 hPa is about FL300-FL340.
ISSR_PRESSURE_RANGE_HPA: tuple[float, float] = (250.0, 300.0)

#: Reference level [hPa] for a flight crossing the ISSR (250 hPa is about FL340).
ISSR_LEVEL_HPA = 250.0

#: Relative humidity over ice inside and outside the ISSR.
ISSR_RHI = 1.2
DRY_RHI = 0.3

#: Default grid of :func:`synthetic_met`.
SYNTHETIC_LONGITUDES = np.arange(0.0, 20.5, 1.0)
SYNTHETIC_LATITUDES = np.arange(42.0, 58.5, 1.0)
SYNTHETIC_LEVELS_HPA = np.array(DEFAULT_PRESSURE_LEVELS_HPA)


def synthetic_met(
    start: pd.Timestamp | str = "2024-01-15 08:00",
    hours: int = 8,
    *,
    longitudes: np.ndarray = SYNTHETIC_LONGITUDES,
    latitudes: np.ndarray = SYNTHETIC_LATITUDES,
    levels_hpa: np.ndarray = SYNTHETIC_LEVELS_HPA,
    u_wind: float = 15.0,
    v_wind: float = 0.0,
) -> tuple[MetDataset, MetDataset]:
    """Build a small, analytic ERA5-like weather field with one ISSR.

    The atmosphere is horizontally uniform except for humidity:

    - temperature follows the International Standard Atmosphere (about 221 K at
      250 hPa), cold enough for the Schmidt-Appleman criterion at cruise levels;
    - a uniform wind ``(u_wind, v_wind)`` [m/s] (default: 15 m/s westerly), no
      vertical motion and no cloud ice;
    - relative humidity over ice is :data:`ISSR_RHI` inside :data:`ISSR_BBOX` and
      :data:`ISSR_PRESSURE_RANGE_HPA`, and :data:`DRY_RHI` everywhere else;
    - top-of-atmosphere radiation: 70 % of the incoming sunlight is absorbed and the
      outgoing longwave radiation is 240 W/m2, accumulated over the previous hour
      (J/m2) as in ERA5.

    A flight at FL340 through :data:`ISSR_BBOX` forms a persistent contrail; a flight
    at FL250 (about 376 hPa, dry) or outside the box does not.

    Parameters
    ----------
    start
        First time step (naive UTC).
    hours
        Number of hourly time steps.
    """
    times = pd.date_range(pd.Timestamp(start), periods=hours, freq="h")
    lon = np.asarray(longitudes, dtype=float)
    lat = np.asarray(latitudes, dtype=float)
    level = np.asarray(levels_hpa, dtype=float)
    shape = (lon.size, lat.size, level.size, times.size)

    # Temperature: ISA troposphere, isothermal above the tropopause.
    temperature_1d = np.maximum(288.15 * (level / 1013.25) ** 0.190263, 216.65)
    temperature = np.broadcast_to(temperature_1d[None, None, :, None], shape)

    # Relative humidity over ice: a box-shaped ISSR in a dry atmosphere.
    lon_min, lon_max, lat_min, lat_max = ISSR_BBOX
    p_min, p_max = ISSR_PRESSURE_RANGE_HPA
    in_box = (
        ((lon >= lon_min) & (lon <= lon_max))[:, None, None]
        & ((lat >= lat_min) & (lat <= lat_max))[None, :, None]
        & ((level >= p_min) & (level <= p_max))[None, None, :]
    )
    rhi = np.where(in_box, ISSR_RHI, DRY_RHI)[..., None]
    pressure_pa = (level * 100.0)[None, None, :, None]
    specific_humidity = rhi * thermo.q_sat_ice(temperature, pressure_pa)

    def field(values: np.ndarray | float, units: str) -> tuple:
        data = np.broadcast_to(np.asarray(values, dtype=np.float32), shape)
        return ("longitude", "latitude", "level", "time"), data.copy(), {"units": units}

    met_ds = xr.Dataset(
        {
            "air_temperature": field(temperature, "K"),
            "specific_humidity": field(specific_humidity, "kg kg**-1"),
            "eastward_wind": field(u_wind, "m s**-1"),
            "northward_wind": field(v_wind, "m s**-1"),
            "lagrangian_tendency_of_air_pressure": field(0.0, "Pa s**-1"),
            "specific_cloud_ice_water_content": field(0.0, "kg kg**-1"),
        },
        coords={"longitude": lon, "latitude": lat, "level": level, "time": times},
    )

    # Radiation, accumulated over the hour ending at each time step (ERA5 convention).
    lon2, lat2 = np.meshgrid(lon, lat, indexing="ij")
    mid_hour = (times - pd.Timedelta(minutes=30)).to_numpy()
    incoming = np.stack(
        [geo.solar_direct_radiation(lon2, lat2, np.full(lon2.shape, t)) for t in mid_hour],
        axis=-1,
    )[:, :, None, :]  # (lon, lat, level=1, time)
    rad_shape = (lon.size, lat.size, 1, times.size)
    seconds = 3600.0
    tsr = (0.7 * incoming * seconds).astype(np.float32)
    ttr = np.full(rad_shape, -240.0 * seconds, dtype=np.float32)
    dims = ("longitude", "latitude", "level", "time")
    rad_ds = xr.Dataset(
        {
            "top_net_solar_radiation": (dims, tsr, {"units": "J m**-2"}),
            "top_net_thermal_radiation": (dims, ttr, {"units": "J m**-2"}),
        },
        coords={"longitude": lon, "latitude": lat, "level": [-1.0], "time": times},
    )

    met_ds.attrs["synthetic"] = 1
    rad_ds.attrs["synthetic"] = 1
    return MetDataset(met_ds, **_ERA5_ATTRS), MetDataset(rad_ds, **_ERA5_ATTRS)
