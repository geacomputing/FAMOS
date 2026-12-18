#!/usr/bin/env python3
# Marco Miani
# Special Research Scientist | Physical Oceanography
# Oceanography Center
# University of Cyprus
"""Download and extract hourly meteorology and waves at a coastal location."""

from __future__ import annotations
import calendar
import hashlib
import json
import math
import os
import pprint
from pathlib import Path
import subprocess
import sys
import urllib.request
import zipfile
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent
ERA = "reanalysis-era5-single-levels"
CERRA = "reanalysis-cerra-single-levels"
MY = "cmems_mod_med_wav_my_4.2km_PT1H-i"
AN = "cmems_mod_med_wav_anfc_4.2km_PT1H-i"
WV = [
    "VHM0",
    "VTM02",
    "VTPK",
    "VMDR",
    "VHM0_SW1",
    "VHM0_SW2",
    "VHM0_WW",
    "VSDX",
    "VSDY",
]
# NetCDF aliases returned by the CDS converter.
AV = {
    "t2m": "2m_temperature",
    "d2m": "2m_dewpoint_temperature",
    "msl": "mean_sea_level_pressure",
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
    "tp": "total_precipitation",
    "fg10": "10m_wind_gust_since_previous_post_processing",
}


def fail(message):
    raise ValueError(message)


def load_config():
    # Interpret calendar dates in the configured time zone before converting
    # to UTC. The exclusive stop handles daylight-saving days without assuming
    # that every local calendar day has 24 hours.
    c = json.loads((ROOT / "config.json").read_text())
    loc = c["location"]
    lat, lon = float(loc["latitude"]), float(loc["longitude"])
    if not (-90 <= lat <= 90 and -180 <= lon <= 180 and loc["name"].strip()):
        fail("Invalid location")
    for key in ("offset_before_days", "offset_after_days"):
        if isinstance(c[key], bool) or not isinstance(c[key], int) or c[key] < 0:
            fail(f"{key} must be a non-negative integer")
    if c["time_reference"] not in ("UTC", "Asia/Nicosia"):
        fail("time_reference must be UTC or Asia/Nicosia")
    if c["datasets"]["atmosphere"] not in ("auto", "era5", "cerra") or c["datasets"][
        "marine"
    ] not in ("auto", "reanalysis", "analysis"):
        fail("Invalid dataset selection")
    if not 0 < float(c["search_radius_degrees"]) <= 5:
        fail("search_radius_degrees must be between 0 and 5")
    start = datetime.strptime(c["start_date"], "%Y-%m-%d").date()
    end = datetime.strptime(c["end_date"], "%Y-%m-%d").date()
    if end < start:
        fail("end_date precedes start_date")
    z = ZoneInfo(c["time_reference"])

    def midnight(d):
        return datetime.combine(d, datetime.min.time(), tzinfo=z).astimezone(
            timezone.utc
        )

    # A half-open interval makes the inclusive final calendar date explicit.
    # The final hourly timestamp is one hour before the exclusive stop.
    original = (midnight(start), midnight(end + timedelta(days=1)))
    expanded = (
        midnight(start - timedelta(days=c["offset_before_days"])),
        midnight(end + timedelta(days=c["offset_after_days"] + 1)),
    )
    if any(t.minute or t.second for t in expanded):
        fail("Window is not aligned to UTC hours")
    for p in c["paths"].values():
        (ROOT / p).mkdir(parents=True, exist_ok=True)
    (ROOT / c["paths"]["data"] / "raw").mkdir(parents=True, exist_ok=True)
    return c, original, expanded


def stac_extent(dataset):
    # Fail closed if the provider catalogue cannot be reached: a network error
    # does not prove that the preferred product is unavailable.
    url = f"https://cds.climate.copernicus.eu/api/catalogue/v1/collections/{dataset}"
    with urllib.request.urlopen(url, timeout=30) as f:
        x = json.load(f)
    bounds = x["extent"]["temporal"]["interval"][0]
    return tuple(pd.Timestamp(v).tz_convert("UTC") if v else None for v in bounds)


def marine_extent(dataset):
    # Use the hourly service's live time axis, rather than a stale product page.
    import copernicusmarine

    cat = copernicusmarine.describe(
        dataset_id=dataset, disable_progress_bar=True, raise_on_error=True
    )
    for product in cat.model_dump(mode="json")["products"]:
        for ds in product["datasets"]:
            if ds["dataset_id"] != dataset:
                continue
            for version in ds["versions"]:
                for part in version["parts"]:
                    for service in part["services"]:
                        if service["service_short_name"] not in (
                            "geoseries",
                            "timeseries",
                        ):
                            continue
                        var = next(
                            (
                                v
                                for v in service["variables"]
                                if v["short_name"] == "VHM0"
                            ),
                            None,
                        )
                        if var:
                            coord = next(
                                (
                                    x
                                    for x in var["coordinates"]
                                    if x["coordinate_id"] == "time"
                                ),
                                None,
                            )
                            if coord and coord["coordinate_unit"].startswith(
                                "milliseconds since 1970-01-01"
                            ):
                                return (
                                    pd.to_datetime(
                                        coord["minimum_value"], unit="ms", utc=True
                                    ),
                                    pd.to_datetime(
                                        coord["maximum_value"], unit="ms", utc=True
                                    ),
                                )
    fail(f"No usable time coverage in marine catalogue for {dataset}")


def covers(extent, start, end):
    a, b = extent
    return (a is None or pd.Timestamp(start) >= a) and (
        b is None or pd.Timestamp(end) <= b
    )


def select_sources(c, window):
    start, stop = window
    last = stop - timedelta(hours=1)
    atmospheric = c["datasets"]["atmosphere"]
    ce = stac_extent(CERRA)
    if atmospheric == "auto":
        atmospheric = "cerra" if covers(ce, start, last) else "era5"
    if atmospheric == "cerra":
        # CERRA has 3-hourly analyses and accumulated forecast leads; silently
        # substituting ERA5 when CERRA is available would misrepresent provenance.
        fail(
            "CERRA selected/available; hourly CERRA forecast extraction is not yet implemented. Set atmosphere to era5 to explicitly use ERA5."
        )
    if not covers(stac_extent(ERA), start, last):
        fail("ERA5 catalogue does not cover the complete expanded window")
    # Select one marine product for the entire interval, avoiding a hidden
    # boundary between products with different provenance and update cycles.
    marine = c["datasets"]["marine"]
    extent = marine_extent(MY) if marine in ("auto", "reanalysis") else None
    if marine == "auto":
        marine = "reanalysis" if covers(extent, start, last) else "analysis"
    ident = MY if marine == "reanalysis" else AN
    if not covers(
        extent if marine == "reanalysis" else marine_extent(ident), start, last
    ):
        fail(f"{ident} does not cover the complete expanded window")
    return (
        ERA,
        ident,
        f"CERRA catalogue coverage {ce}; marine reanalysis coverage {extent}; selected {ident}",
    )


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:20]


def requests_for(c, window, atmosphere, marine):
    # CDS requests whole UTC days and separates instantaneous, accumulation and
    # maximum fields to avoid heterogeneous NetCDF ZIP responses. Exact hours
    # are selected and checked only after download. Hashes identify requests.
    start, stop = window
    last = stop - timedelta(hours=1)
    lat, lon, radius = (
        float(c["location"]["latitude"]),
        float(c["location"]["longitude"]),
        float(c["search_radius_degrees"]),
    )
    raw = (ROOT / c["paths"]["data"] / "raw").resolve()
    requests = []
    days = pd.date_range(start.date(), last.date(), freq="D")
    for (year, month), group in pd.Series(days).groupby([days.year, days.month]):
        for kind, names in [
            ("instant", ["t2m", "d2m", "msl", "u10", "v10"]),
            ("precipitation", ["tp"]),
            ("gust", ["fg10"]),
        ]:
            req = {
                "product_type": ["reanalysis"],
                "variable": [AV[n] for n in names],
                "year": [str(year)],
                "month": [f"{month:02d}"],
                "day": [f"{d.day:02d}" for d in group],
                "time": [f"{h:02d}:00" for h in range(24)],
                "data_format": "netcdf",
                "download_format": "unarchived",
                "area": [
                    min(90, lat + radius),
                    max(-180, lon - radius),
                    max(-90, lat - radius),
                    min(180, lon + radius),
                ],
            }
            ident = digest([atmosphere, req])
            requests.append(
                {
                    "dataset": atmosphere,
                    "request": req,
                    "target": str(raw / f"cds_{kind}_{ident}.nc"),
                    "variables": names,
                }
            )
    m = {
        "dataset_id": marine,
        "variables": WV,
        "minimum_longitude": max(-180, lon - radius),
        "maximum_longitude": min(180, lon + radius),
        "minimum_latitude": max(-90, lat - radius),
        "maximum_latitude": min(90, lat + radius),
        "start_datetime": start.strftime("%Y-%m-%dT%H:%M:%S"),
        "end_datetime": last.strftime("%Y-%m-%dT%H:%M:%S"),
        "coordinates_selection_method": "inside",
        "disable_progress_bar": True,
        "raise_if_updating": True,
    }
    target = raw / f"marine_{digest(m)}.nc"
    m.update(output_directory=str(raw), output_filename=target.name)
    if c["credentials"].get("marine"):
        m["credentials_file"] = str(
            (ROOT / c["credentials"]["marine"]).expanduser().resolve()
        )
    return requests, m


def generate(c, requests, marine):
    # Requests are self-contained; credentials are read from the standard clients
    # or the configured credential file, never embedded as secrets.
    cred = c["credentials"].get("cds")
    cred = str((ROOT / cred).expanduser().resolve()) if cred else None
    cds = """#!/usr/bin/env python3
# Marco Miani
# Special Research Scientist | Physical Oceanography
# Oceanography Center
# University of Cyprus
# Generated from config.json; requests and destinations are resolved at generation time.
import json, os, pathlib, zipfile
import cdsapi, xarray as xr, pandas as pd
REQUESTS = %s
CREDENTIALS = %r
if CREDENTIALS:
    os.environ["CDSAPI_RC"] = CREDENTIALS
client = cdsapi.Client()
# Each request is saved separately so the provider response remains intact.
for item in REQUESTS:
    target = pathlib.Path(item["target"])
    target.parent.mkdir(parents=True, exist_ok=True)
    # Reuse a file only when every expected timestamp and variable is present.
    def valid(path):
        try:
            with xr.open_dataset(path) as ds:
                time = ds["valid_time"] if "valid_time" in ds.coords else ds["time"]
                got = pd.DatetimeIndex(time.values)
                req = item["request"]
                dates = ["{}-{}-{}T{}:00".format(req["year"][0], req["month"][0], day, hour) for day in req["day"] for hour in req["time"]]
                expected = pd.DatetimeIndex(pd.to_datetime(dates))
                return all(v in ds for v in item["variables"]) and not got.has_duplicates and expected.isin(got).all()
        except Exception:
            return False
    if target.exists() and valid(target):
        print("Reusing", target, flush=True)
        continue
    # A partial transfer never replaces a previously validated download.
    tmp = target.with_suffix(".part")
    tmp.unlink(missing_ok=True)
    client.retrieve(item["dataset"], item["request"], str(tmp))
    if zipfile.is_zipfile(tmp) or not valid(tmp):
        raise RuntimeError(f"Invalid or unexpected CDS response: {tmp}")
    tmp.replace(target)
""" % (pprint.pformat(requests, width=100, sort_dicts=False), cred)
    mar = """#!/usr/bin/env python3
# Marco Miani
# Special Research Scientist | Physical Oceanography
# Oceanography Center
# University of Cyprus
# Generated from config.json; requests and destinations are resolved at generation time.
import json, pathlib
import copernicusmarine, xarray as xr, pandas as pd
REQUEST = %s
target = pathlib.Path(REQUEST["output_directory"]) / REQUEST["output_filename"]
# Check all hours and variables before reusing or accepting the subset.
def valid(path):
    try:
        with xr.open_dataset(path) as ds:
            got = pd.DatetimeIndex(ds.time.values)
            expected = pd.date_range(REQUEST["start_datetime"], REQUEST["end_datetime"], freq="h")
            return all(v in ds for v in REQUEST["variables"]) and not got.has_duplicates and expected.isin(got).all()
    except Exception:
        return False
if target.exists() and valid(target):
    print("Reusing", target, flush=True)
else:
    # Download to a staging file before an atomic rename.
    request = dict(REQUEST)
    request["output_filename"] = target.stem + ".part.nc"
    tmp = target.with_name(request["output_filename"])
    tmp.unlink(missing_ok=True)
    copernicusmarine.subset(**request)
    if not valid(tmp):
        raise RuntimeError(f"Invalid marine response: {tmp}")
    tmp.replace(target)
""" % pprint.pformat(marine, width=100, sort_dicts=False)
    for name, text in [("download_cds.py", cds), ("download_marine.py", mar)]:
        p = ROOT / name
        p.write_text(text)
        p.chmod(0o755)


def open_cds(requests):
    # CDS NetCDF uses valid_time and may provide expver as an auxiliary
    # coordinate. Keep source files intact and normalise only in memory.
    groups = []
    for kind in ("instant", "precipitation", "gust"):
        files = [x["target"] for x in requests if f"cds_{kind}_" in x["target"]]
        pieces = []
        for f in files:
            with xr.open_dataset(f) as d:
                ds = d.load()
            if "valid_time" in ds.coords:
                ds = ds.rename({"valid_time": "time"})
            ds = ds.drop_vars(
                [x for x in ("number", "expver") if x in ds.variables], errors="ignore"
            )
            pieces.append(ds)
        groups.append(xr.concat(pieces, dim="time").sortby("time"))
    return xr.merge(groups, join="exact", compat="no_conflicts")


def check_time(ds, times, label):
    # Reordering and selecting existing hours is allowed; interpolation is not.
    idx = pd.DatetimeIndex(ds.time.values)
    if idx.has_duplicates:
        fail(f"{label} has duplicate timestamps")
    missing = times.difference(idx)
    if len(missing):
        fail(
            f"{label} missing {len(missing)} hours, first {missing[0]} (no interpolation)"
        )
    return ds.sel(time=times)


def nearest(ds, fields, lat, lon, label):
    # Compute great-circle distances on each source grid independently. A
    # permanently valid cell avoids switching locations across the time series.
    if ds.latitude.ndim != 1 or ds.longitude.ndim != 1:
        fail(f"{label}: unsupported non-rectilinear grid")
    yy, xx = np.meshgrid(ds.latitude.values, ds.longitude.values, indexing="ij")
    a = np.radians(yy - lat)
    b = np.radians(xx - lon)
    h = (
        np.sin(a / 2) ** 2
        + np.cos(np.radians(lat)) * np.cos(np.radians(yy)) * np.sin(b / 2) ** 2
    )
    dist = 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    # A point is appropriate only if every required field is finite at every requested hour.
    valid = np.ones(yy.shape, dtype=bool)
    for field in fields:
        x = ds[field]
        extra = set(x.dims) - {"time", "latitude", "longitude"}
        if extra:
            fail(f"{label}: unexpected dimensions for {field}: {extra}")
        valid &= np.isfinite(x.transpose("time", "latitude", "longitude").values).all(
            axis=0
        )
    if not valid.any():
        fail(
            f"{label}: no grid point with all variables present for all hours; enlarge search area or inspect source"
        )
    index = np.unravel_index(np.argmin(np.where(valid, dist, np.inf)), dist.shape)
    return (
        ds.isel(latitude=index[0], longitude=index[1]),
        float(yy[index]),
        float(xx[index]),
        float(dist[index]),
    )


def units(ds, requirements):
    # Do not silently convert unknown units; source schema changes must be reviewed.
    for var, allowed in requirements.items():
        u = str(ds[var].attrs.get("units", "")).strip().lower().replace("**", "^")
        if u not in allowed:
            fail(f"Unexpected units for {var}: {u!r}; expected {allowed}")


def process(c, orig, window, requests, marine, decision):
    # Align both sources to the exact UTC window before choosing their separate
    # grid points; this also exposes missing or duplicated source timestamps.
    start, stop = window
    times = pd.date_range(
        start.replace(tzinfo=None),
        (stop - timedelta(hours=1)).replace(tzinfo=None),
        freq="h",
    )
    cds = check_time(open_cds(requests), times, "CDS")
    with xr.open_dataset(
        Path(marine["output_directory"]) / marine["output_filename"]
    ) as m:
        waves = check_time(m.load(), times, "Marine")
    lat, lon = float(c["location"]["latitude"]), float(c["location"]["longitude"])
    a, alat, alon, adist = nearest(cds, list(AV), lat, lon, "CDS")
    w, wlat, wlon, wdist = nearest(waves, WV, lat, lon, "Marine")
    units(
        a,
        {
            "t2m": {"k"},
            "d2m": {"k"},
            "msl": {"pa"},
            "u10": {"m s**-1", "m s^-1", "m s-1", "m/s"},
            "v10": {"m s**-1", "m s^-1", "m s-1", "m/s"},
            "fg10": {"m s**-1", "m s^-1", "m s-1", "m/s"},
            "tp": {"m"},
        },
    )
    units(
        w,
        {
            x: (
                {"m"}
                if x in ("VHM0", "VHM0_SW1", "VHM0_SW2", "VHM0_WW")
                else (
                    {"s"}
                    if x in ("VTM02", "VTPK")
                    else (
                        {"degree", "degrees"}
                        if x == "VMDR"
                        else {"m s-1", "m s^-1", "m s**-1", "m/s"}
                    )
                )
            )
            for x in WV
        },
    )

    def v(x):
        return np.asarray(x.values, dtype=float)

    t, dew, u, vv = v(a.t2m) - 273.15, v(a.d2m) - 273.15, v(a.u10), v(a.v10)
    # Bolton saturation vapour pressure approximation, over water.
    rh = 100 * np.exp(17.67 * dew / (dew + 243.5) - 17.67 * t / (t + 243.5))
    # The components point east and north. Meteorological direction instead
    # identifies the direction the wind comes from, clockwise from north.
    speed = np.hypot(u, vv)
    direction = (270 - np.degrees(np.arctan2(vv, u))) % 360
    direction[speed < 1e-12] = np.nan  # calm wind has no direction
    # Independent swell partitions carry additive spectral variance, so their
    # combined significant height is the root-sum-square of partition heights.
    sw1, sw2 = v(w.VHM0_SW1), v(w.VHM0_SW2)
    # Keep conversions explicit: K to Celsius, Pa to hPa, and metres of
    # water equivalent to millimetres. ERA5 precipitation is already hourly;
    # it must not be differenced as a cumulative daily series.
    vals = {
        "air_temperature": (t, "degree_Celsius", "Air temperature at 2 m"),
        "relative_humidity": (
            rh,
            "%",
            "Relative humidity at 2 m, derived from dew point",
        ),
        "mean_sea_level_pressure": (v(a.msl) / 100, "hPa", "Mean sea level pressure"),
        "precipitation": (v(a.tp) * 1000, "mm", "Precipitation in preceding hour"),
        "eastward_wind": (u, "m s-1", "10 m eastward wind"),
        "northward_wind": (vv, "m s-1", "10 m northward wind"),
        "wind_speed": (speed, "m s-1", "10 m wind speed"),
        "wind_from_direction": (direction, "degree", "10 m wind direction from"),
        "wind_gust": (v(a.fg10), "m s-1", "Maximum 10 m gust in preceding hour"),
        "significant_wave_height": (v(w.VHM0), "m", "Significant wave height"),
        "mean_wave_period": (v(w.VTM02), "s", "Mean wave period Tm02"),
        "peak_wave_period": (v(w.VTPK), "s", "Peak wave period"),
        "mean_wave_from_direction": (v(w.VMDR), "degree", "Mean wave direction from"),
        "significant_swell_height": (
            np.hypot(sw1, sw2),
            "m",
            "Combined primary and secondary significant swell height",
        ),
        "primary_swell_height": (sw1, "m", "Primary significant swell height"),
        "secondary_swell_height": (sw2, "m", "Secondary significant swell height"),
        "wind_wave_height": (v(w.VHM0_WW), "m", "Significant wind wave height"),
        "eastward_stokes_drift": (v(w.VSDX), "m s-1", "Surface eastward Stokes drift"),
        "northward_stokes_drift": (
            v(w.VSDY),
            "m s-1",
            "Surface northward Stokes drift",
        ),
    }
    if (v(a.tp) < -1e-7).any():
        fail("Negative precipitation outside numerical tolerance")
    if ((rh < 0) | (rh > 105)).any():
        fail("Relative humidity outside plausible range")
    for name, (value, _, _) in vals.items():
        if name != "wind_from_direction" and not np.isfinite(value).all():
            fail(f"Missing output values: {name}")
    metadata = {
        "location": c["location"],
        "requested_window_local": [c["start_date"], c["end_date"]],
        "requested_window_utc_half_open": [str(x) for x in orig],
        "expanded_window_utc_half_open": [str(x) for x in window],
        "time_reference": c["time_reference"],
        "atmosphere_dataset": ERA,
        "marine_dataset": marine["dataset_id"],
        "selection": decision,
        "atmosphere_grid": {"latitude": alat, "longitude": alon, "distance_km": adist},
        "marine_grid": {"latitude": wlat, "longitude": wlon, "distance_km": wdist},
        "resolution": "hourly; ERA5 0.25 degrees; Mediterranean waves 1/24 degree",
        "method": "Nearest grid point with all requested variables finite for all hours, separately per source, within configured bounding box. Great-circle distance; no interpolation.",
        "limitations": "Model grid-cell values, not point observations. ERA5 may be preliminary ERA5T. Marine analysis is a rolling archive when selected. Relative humidity uses Bolton water formula; supersaturation is not clipped. Swell combines partition energies as sqrt(SW1^2+SW2^2). Wind and wave directions are from. Precipitation and gust refer to preceding hour ending at timestamp; instantaneous variables refer to timestamp. Calm wind direction is undefined.",
        "sources": [
            "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels",
            "https://confluence.ecmwf.int/pages/viewpage.action?pageId=185086725",
            "https://documentation.marine.copernicus.eu/PUM/CMEMS-MED-PUM-006-012.pdf",
            "https://documentation.marine.copernicus.eu/PUM/CMEMS-MED-PUM-006-017.pdf",
        ],
        "variables": {
            k: {"units": unit, "description": desc}
            for k, (_, unit, desc) in vals.items()
        },
    }
    # Fingerprint the unmodified source files and retain provider attributes.
    # These hashes identify precisely which data produced the deliverables.
    metadata["downloaded_files"] = []
    for path in [Path(r["target"]) for r in requests] + [
        Path(marine["output_directory"]) / marine["output_filename"]
    ]:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        with xr.open_dataset(path) as source:
            expver = (
                np.unique(source["expver"].values).astype(str).tolist()
                if "expver" in source
                else []
            )
            attrs = {
                key: str(source.attrs[key])
                for key in (
                    "title",
                    "institution",
                    "source",
                    "bulletin_type",
                    "bulletin_date",
                    "history",
                )
                if key in source.attrs
            }
        metadata["downloaded_files"].append(
            {
                "path": str(path),
                "sha256": h.hexdigest(),
                "expver": expver,
                "source_attributes": attrs,
            }
        )
    out = ROOT / c["paths"]["output"]
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({k: x[0] for k, x in vals.items()}, index=times.copy())
    frame.index.name = "time_utc"
    frame.to_csv(
        out / "metocean_hourly.csv.tmp",
        date_format="%Y-%m-%dT%H:%M:%SZ",
        float_format="%.17g",
    )
    ds = xr.Dataset(
        {
            k: ("time", value, {"units": unit, "long_name": desc})
            for k, (value, unit, desc) in vals.items()
        },
        coords={"time": times},
    )
    # Time bounds describe the preceding hour. Cell methods distinguish
    # interval totals/maxima from the instantaneous variables at each hour.
    ds.time.attrs.update({"standard_name": "time", "bounds": "time_bounds"})
    ds["time_bounds"] = (
        ("time", "bounds"),
        np.column_stack((times.values - np.timedelta64(1, "h"), times.values)),
    )
    for prefix, latitude, longitude in [
        ("atmosphere", alat, alon),
        ("marine", wlat, wlon),
    ]:
        ds[f"{prefix}_latitude"] = xr.DataArray(
            latitude, attrs={"standard_name": "latitude", "units": "degrees_north"}
        )
        ds[f"{prefix}_longitude"] = xr.DataArray(
            longitude, attrs={"standard_name": "longitude", "units": "degrees_east"}
        )
    for name in vals:
        prefix = (
            "atmosphere"
            if name
            in (
                "air_temperature",
                "relative_humidity",
                "mean_sea_level_pressure",
                "precipitation",
                "eastward_wind",
                "northward_wind",
                "wind_speed",
                "wind_from_direction",
                "wind_gust",
            )
            else "marine"
        )
        ds[name].attrs["coordinates"] = f"{prefix}_latitude {prefix}_longitude"
        ds[name].attrs["cell_methods"] = (
            "time: sum"
            if name == "precipitation"
            else "time: maximum" if name == "wind_gust" else "time: point"
        )
    ds.attrs.update(
        {
            "Conventions": "CF-1.10",
            "title": f'Hourly meteorology and sea state: {c["location"]["name"]}',
            "history": f"Created {datetime.now(timezone.utc).isoformat()}",
            "source": f'{ERA}; {marine["dataset_id"]}',
            "comment": json.dumps(metadata, ensure_ascii=False),
        }
    )
    # Explicit, matching time encodings keep the time coordinate and its
    # preceding-hour bounds consistent under CF conventions.
    time_encoding = {
        "units": "hours since 1970-01-01 00:00:00",
        "calendar": "proleptic_gregorian",
    }
    ds.to_netcdf(
        out / "metocean_hourly.nc.tmp",
        encoding={"time": time_encoding, "time_bounds": dict(time_encoding)},
    )
    (out / "metadata.txt.tmp").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
    )
    for filename in ("metocean_hourly.csv", "metocean_hourly.nc", "metadata.txt"):
        (out / (filename + ".tmp")).replace(out / filename)
    print(f"Wrote {len(times)} hours to {out}")


def main():
    c, orig, window = load_config()
    atm, marine, decision = select_sources(c, window)
    print(decision, flush=True)
    reqs, m = requests_for(c, window, atm, marine)
    generate(c, reqs, m)
    for script in ("download_cds.py", "download_marine.py"):
        subprocess.run([sys.executable, str(ROOT / script)], check=True)
    process(c, orig, window, reqs, m, decision)
    # Plots and the archive are produced only after extraction succeeds.
    for script in ("generate_plots.py", "package_results.py"):
        subprocess.run([sys.executable, str(ROOT / script)], check=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as e:
        print(f"Workflow failed: {e}", file=sys.stderr)
        sys.exit(1)
