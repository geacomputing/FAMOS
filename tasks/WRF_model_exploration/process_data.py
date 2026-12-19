#!/usr/bin/env python3
"""Extract native-grid WRF surface fields; see README for assumptions."""
WRF_CYI_FILENAME = "wrf_cyi.nc"
WRF_DOM_FILENAME = "wrf_dom.nc"

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    for directory in ("input_data", "output_data", "plots", "metadata"):
        (ROOT / directory).mkdir(exist_ok=True)
    files = {"cyi": ROOT / "input_data" / WRF_CYI_FILENAME,
             "dom": ROOT / "input_data" / WRF_DOM_FILENAME}
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise ValueError("Missing input file(s): " + ", ".join(missing))
    import numpy as np
    import pandas as pd
    import xarray as xr
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import cartopy.crs as ccrs
    import pyproj

    cfg = json.loads((ROOT / "config.json").read_text())
    tz = cfg["timezone"]
    if tz not in ("UTC", "Asia/Nicosia"):
        raise ValueError("timezone must be UTC or Asia/Nicosia")
    if cfg["map_variable"] != "temperature_2m":
        raise ValueError("Only temperature_2m is supported for map_variable")
    formats = set(cfg["output_formats"])
    if not formats <= {"png", "pdf", "svg", "csv", "netcdf"}:
        raise ValueError("Unsupported output format")
    extent = cfg["map_extent"]
    if len(extent) != 4 or extent[0] >= extent[1] or extent[2] >= extent[3]:
        raise ValueError("map_extent must be [west, east, south, north]")
    geod = pyproj.Geod(ellps="WGS84")
    labels = {"cyi": "Cyprus Institute", "dom": "Department of Meteorology"}
    colors = {"cyi": "tab:blue", "dom": "tab:orange"}
    meta_names = {"cyi": "wrf_cyprus_institute_metadata.txt", "dom": "wrf_department_meteorology_metadata.txt"}

    def metadata(ds, path):
        lines = ["GLOBAL ATTRIBUTES"]
        lines += [f"{k}: {v}" for k, v in sorted(ds.attrs.items())] or ["Unavailable"]
        lines += ["", "DIMENSIONS"] + [f"{k}: {v}" for k, v in ds.sizes.items()]
        lines += ["", "PROJECTION ATTRIBUTES"]
        keys = ("MAP_PROJ", "MAP_PROJ_CHAR", "TRUELAT1", "TRUELAT2", "STAND_LON", "CEN_LAT", "CEN_LON", "DX", "DY", "POLE_LAT", "POLE_LON")
        lines += [f"{k}: {ds.attrs.get(k, 'Unavailable')}" for k in keys]
        fields = ("long_name", "description", "standard_name", "units", "missing_value", "_FillValue", "valid_range", "scale_factor", "add_offset", "stagger", "coordinates", "grid_mapping")
        for name in sorted(ds.variables):
            v = ds[name]
            lines += ["", f"VARIABLE: {name}", f"short_name: {name}", f"dimensions: {v.dims}", f"shape: {v.shape}", f"data_type: {v.dtype}"]
            lines += [f"{key}: {v.attrs.get(key, 'Unavailable')}" for key in fields]
            lines += [f"additional attribute {k}: {val}" for k, val in sorted(v.attrs.items()) if k not in fields]
        path.write_text("\n".join(lines) + "\n")

    def times(ds):
        if "Times" in ds:
            vals = ds.Times.values
            if vals.ndim == 2:
                vals = [b"".join(row).decode() if row.dtype.kind == "S" else "".join(row) for row in vals]
            else:
                vals = [v.decode() if isinstance(v, bytes) else str(v) for v in vals]
            return pd.DatetimeIndex(pd.to_datetime([v.replace("_", " ") for v in vals], utc=True))
        for name in ("time", "Time", "XTIME"):
            if name in ds and np.issubdtype(ds[name].dtype, np.datetime64):
                return pd.DatetimeIndex(pd.to_datetime(ds[name].values, utc=True))
        raise ValueError("Cannot decode timestamps: expected WRF Times or a CF datetime coordinate")

    def coord(ds, names):
        for name in names:
            if name in ds:
                a = ds[name]
                while a.ndim > 2:
                    a = a.isel({a.dims[0]: 0})
                if a.ndim == 2:
                    return a
        raise ValueError(f"Missing two-dimensional coordinate; tried {names}")

    def series(ds, name, ydim, xdim, iy, ix, ntime):
        if name not in ds:
            raise ValueError(f"Required variable {name} is unavailable")
        a = ds[name]
        if ydim not in a.dims or xdim not in a.dims:
            raise ValueError(f"{name} is not on the mass grid; staggering requires dataset-specific handling")
        a = a.isel({ydim: iy, xdim: ix}).squeeze(drop=True)
        values = np.asarray(a.values, dtype=float)
        if values.ndim == 0:
            values = np.full(ntime, values)
        if values.ndim != 1 or len(values) != ntime:
            raise ValueError(f"Unexpected dimensions for {name}: {a.dims} {a.shape}")
        return values

    def temp_c(a, units):
        u = units.lower().strip().replace("°", "")
        if u in ("k", "kelvin"):
            return a - 273.15
        if u in ("c", "degc", "celsius", "degree_celsius", "degrees_celsius"):
            return a
        raise ValueError(f"Unknown temperature units: {units!r}")

    def wind_units(ds, name):
        u = str(ds[name].attrs.get("units", "")).lower().replace(" ", "")
        if u not in ("m/s", "ms-1", "m.s-1", "m*s-1", "ms**-1", "m s-1".replace(" ", "")):
            raise ValueError(f"Unsupported or missing {name} units: {u!r}")

    def projection(ds):
        a = ds.attrs
        code = int(a.get("MAP_PROJ", -1))
        base = "+R=6370000 +units=m +no_defs"
        if code == 1:
            spec = f"+proj=lcc +lat_1={a['TRUELAT1']} +lat_2={a.get('TRUELAT2', a['TRUELAT1'])} +lat_0={a['CEN_LAT']} +lon_0={a['STAND_LON']} {base}"
        elif code == 2:
            lat = float(a["TRUELAT1"])
            spec = f"+proj=stere +lat_0={90 if lat >= 0 else -90} +lat_ts={lat} +lon_0={a['STAND_LON']} {base}"
        elif code == 3:
            spec = f"+proj=merc +lat_ts={a['TRUELAT1']} +lon_0={a['STAND_LON']} {base}"
        else:
            raise ValueError(f"Unsupported WRF MAP_PROJ={code}; cannot safely infer projected cell boundaries")
        crs = pyproj.CRS.from_proj4(spec)
        return (pyproj.Transformer.from_crs(4326, crs, always_xy=True),
                pyproj.Transformer.from_crs(crs, 4326, always_xy=True))

    def cell_edges(lat, lon, ds):
        forward, inverse = projection(ds)
        x, y = forward.transform(lon, lat)
        x, y = np.asarray(x), np.asarray(y)
        # WRF mass points must form a rectilinear grid in its own projection.
        xx, yy = np.nanmean(x, axis=0), np.nanmean(y, axis=1)
        dx, dy = np.diff(xx), np.diff(yy)
        if min(len(dx), len(dy)) < 1 or not np.all(np.isfinite([*dx, *dy])):
            raise ValueError("Grid requires at least two finite points in each direction")
        scale = min(np.median(np.abs(dx)), np.median(np.abs(dy)))
        if scale <= 0 or np.nanmax(np.abs(x - xx[None, :])) > scale * .05 or np.nanmax(np.abs(y - yy[:, None])) > scale * .05:
            raise ValueError("Grid is not rectilinear in declared WRF projection; cannot infer cell corners safely")
        def edges(v):
            return np.r_[v[0] - (v[1]-v[0])/2, (v[:-1]+v[1:])/2, v[-1] + (v[-1]-v[-2])/2]
        xe, ye = np.meshgrid(edges(xx), edges(yy))
        elon, elat = inverse.transform(xe, ye)
        return elon, elat

    def local_time(value):
        t = pd.Timestamp(value)
        if t.tzinfo is None:
            t = t.tz_localize(tz, ambiguous="raise", nonexistent="raise")
        return t.tz_convert("UTC")

    datasets, records = {}, {}
    try:
        for key, path in files.items():
            raw = xr.open_dataset(path, decode_cf=False, mask_and_scale=False)
            metadata(raw, ROOT / "metadata" / meta_names[key])
            raw.close()
            ds = xr.open_dataset(path, decode_times=True, mask_and_scale=True)
            datasets[key] = ds
            lat_da = coord(ds, ("XLAT", "XLAT_M", "lat", "latitude"))
            lon_da = coord(ds, ("XLONG", "XLONG_M", "lon", "longitude"))
            if lat_da.dims != lon_da.dims or lat_da.shape != lon_da.shape:
                raise ValueError(f"{key}: latitude/longitude grids differ")
            lat, lon = lat_da.values.astype(float), lon_da.values.astype(float)
            ydim, xdim = lat_da.dims
            _, _, dist = geod.inv(np.full(lat.shape, cfg["longitude"]), np.full(lat.shape, cfg["latitude"]), lon, lat)
            if not np.isfinite(dist).any():
                raise ValueError(f"{key}: no valid grid coordinates")
            iy, ix = np.unravel_index(np.nanargmin(dist), dist.shape)
            t = times(ds)
            if t.has_duplicates or not t.is_monotonic_increasing:
                raise ValueError(f"{key}: timestamps must be unique and increasing")
            n = len(t)
            get = lambda name: series(ds, name, ydim, xdim, iy, ix, n)
            for name in ("U10", "V10"):
                wind_units(ds, name)
            u, v = get("U10"), get("V10")
            if "COSALPHA" not in ds or "SINALPHA" not in ds:
                raise ValueError(f"{key}: COSALPHA and SINALPHA are required for an unambiguous rotation")
            c, s = get("COSALPHA"), get("SINALPHA")
            if np.any(np.abs(c*c + s*s - 1) > 1e-4):
                raise ValueError(f"{key}: invalid wind rotation coefficients")
            # Verify coefficient orientation against the geographic direction of the grid X axis.
            i0, i1 = max(0, ix-1), min(lon.shape[1]-1, ix+1)
            if i0 == i1:
                raise ValueError(f"{key}: cannot verify grid X orientation")
            az, _, _ = geod.inv(lon[iy,i0], lat[iy,i0], lon[iy,i1], lat[iy,i1])
            delta = np.abs((np.degrees(np.arctan2(c, s)) - az + 180) % 360 - 180)
            if np.any(delta > 5):
                raise ValueError(f"{key}: rotation coefficients disagree with grid X orientation by up to {np.nanmax(delta):.1f} degrees")
            ref = cfg["wind_reference"][key]
            if ref == "grid":
                ug, vg = u, v
                ue, ve = u*c-v*s, u*s+v*c
            elif ref == "earth":
                ue, ve = u, v
                ug, vg = u*c+v*s, -u*s+v*c
            else:
                raise ValueError(f"{key}: wind_reference must be grid or earth")
            if not np.allclose(np.hypot(ug, vg), np.hypot(ue, ve), rtol=1e-5, atol=1e-5, equal_nan=True):
                raise ValueError(f"{key}: wind speed changed during rotation")
            speed = np.hypot(ue, ve)
            direction = np.where(speed > cfg["calm_threshold_m_s"], (270 - np.degrees(np.arctan2(ve, ue))) % 360, np.nan)
            temp = temp_c(get("T2"), str(ds.T2.attrs.get("units", "")))
            if "RH2" in ds:
                rh = get("RH2")
                unit = str(ds.RH2.attrs.get("units", "")).lower().strip()
                if unit in ("1", "fraction"):
                    rh = rh * 100
                elif unit not in ("%", "percent", "percentage"):
                    raise ValueError(f"{key}: unsupported RH2 units {unit!r}")
            else:
                q, p = get("Q2"), get("PSFC")
                if str(ds.Q2.attrs.get("units", "")).lower().replace(" ", "") not in ("kgkg-1", "kg/kg", "kgkg**-1", "1"):
                    raise ValueError(f"{key}: unsupported Q2 units")
                if str(ds.PSFC.attrs.get("units", "")).lower().strip() not in ("pa", "pascal", "pascals"):
                    raise ValueError(f"{key}: PSFC must be in Pa")
                # Q2 is WRF water vapour mixing ratio, not specific humidity.
                e = p*q/(0.622+q)
                es = 611.2*np.exp(17.67*temp/(temp+243.5))
                rh = 100*e/es
                rh = np.where((q >= 0) & (p > 0), rh, np.nan)
            frame = pd.DataFrame(dict(u10_grid=ug, v10_grid=vg, u10_earth=ue, v10_earth=ve, wind_speed_10m=speed, wind_direction_10m=direction, temperature_2m=temp, relative_humidity_2m=rh), index=t)
            if cfg["start_date"] is not None:
                frame = frame.loc[frame.index >= local_time(cfg["start_date"])]
            if cfg["end_date"] is not None:
                frame = frame.loc[frame.index <= local_time(cfg["end_date"])]
            if frame.empty:
                raise ValueError(f"{key}: no timestamps in configured range")
            dt = np.diff(t.asi8)/1e9
            resolution = "single timestamp" if not len(dt) else f"{np.min(dt):g} to {np.max(dt):g} seconds (min to max)"
            def spacing(axis):
                if axis == 1:
                    _, _, d = geod.inv(lon[:, :-1],lat[:, :-1],lon[:, 1:],lat[:, 1:]); dd = np.hypot(np.diff(lat,axis=1), np.diff(lon,axis=1))
                else:
                    _, _, d = geod.inv(lon[:-1,:],lat[:-1,:],lon[1:,:],lat[1:,:]); dd = np.hypot(np.diff(lat,axis=0), np.diff(lon,axis=0))
                return np.nanmedian(d)/1000, np.nanmedian(dd)
            sx, sy = spacing(1), spacing(0)
            records[key] = dict(frame=frame, times=t, lat=lat, lon=lon, iy=iy, ix=ix, ydim=ydim, xdim=xdim)
            report = (f"Requested: {cfg['latitude']}, {cfg['longitude']}\nSelected: {lat[iy,ix]:.6f}, {lon[iy,ix]:.6f}\nDistance: {dist[iy,ix]/1000:.3f} km\nTemporal resolution: {resolution}\nMedian X spacing: {sx[0]:.3f} km, {sx[1]:.5f} degrees\nMedian Y spacing: {sy[0]:.3f} km, {sy[1]:.5f} degrees\nWind input reference (configured, verify against metadata): {ref}\nRotation speed and orientation checks passed.\n")
            print(f"{labels[key]}:\n{report}")
            (ROOT / "output_data" / f"{key}_report.txt").write_text(report)
            if "csv" in formats:
                frame.tz_convert(tz).to_csv(ROOT / "output_data" / f"{key}_timeseries.csv", index_label="time")
            if "netcdf" in formats:
                out = xr.Dataset.from_dataframe(frame.tz_convert("UTC").tz_localize(None).rename_axis("time"))
                units = dict(u10_grid="m s-1", v10_grid="m s-1", u10_earth="m s-1", v10_earth="m s-1", wind_speed_10m="m s-1", wind_direction_10m="degree", temperature_2m="degree_Celsius", relative_humidity_2m="%")
                for name in out.data_vars:
                    out[name].attrs.update(units=units[name], long_name=name.replace("_", " "))
                out.time.attrs["timezone"] = "UTC"
                out.attrs.update(requested_latitude=cfg["latitude"], requested_longitude=cfg["longitude"], selected_latitude=float(lat[iy,ix]), selected_longitude=float(lon[iy,ix]), distance_km=float(dist[iy,ix]/1000), source_file=path.name)
                out.to_netcdf(ROOT / "output_data" / f"{key}_timeseries.nc")

        def save(fig, name):
            for fmt in formats & {"png", "pdf", "svg"}:
                fig.savefig(ROOT / "plots" / f"{name}.{fmt}", dpi=cfg["dpi"], bbox_inches="tight")
            plt.close(fig)
        def plot_series(names, titles, name):
            fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True, constrained_layout=True)
            for ax, field, title in zip(axes, names, titles):
                for key in files:
                    f = records[key]["frame"]
                    ax.plot(f.index.tz_convert(tz), f[field], label=labels[key], color=colors[key], linewidth=1)
                ax.set_ylabel(title); ax.grid(alpha=.3); ax.legend()
            axes[-1].set_xlabel(f"Time ({tz})")
            axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M", tz=tz))
            save(fig, name)
        plot_series(["wind_speed_10m", "wind_direction_10m", "temperature_2m", "relative_humidity_2m"], ["Wind speed (m/s)", "Wind direction (°)", "Temperature (°C)", "Relative humidity (%)"], "surface_comparison")
        plot_series(["u10_grid", "v10_grid", "u10_earth", "v10_earth"], ["Grid U10 (m/s)", "Grid V10 (m/s)", "Eastward U10 (m/s)", "Northward V10 (m/s)"], "wind_components")
        common = records["cyi"]["times"].intersection(records["dom"]["times"])
        if cfg["map_timestamp"] is not None:
            mt = local_time(cfg["map_timestamp"])
            if mt not in common:
                raise ValueError("map_timestamp must exactly match a timestamp in both datasets; interpolation is disabled")
        elif len(common):
            mt = common[0]
        else:
            raise ValueError("No common timestamps for the map; choose input files with an exact common time")
        maps = []
        for key, ds in datasets.items():
            r = records[key]; a = ds.T2
            time_dims = [d for d in a.dims if d not in (r["ydim"], r["xdim"])]
            if len(time_dims) != 1:
                raise ValueError(f"{key}: unexpected T2 dimensions for mapping: {a.dims}")
            field = a.isel({time_dims[0]: r["times"].get_loc(mt)}).transpose(r["ydim"],r["xdim"])
            z = temp_c(field.values.astype(float), str(a.attrs.get("units", "")))
            elon, elat = cell_edges(r["lat"], r["lon"], ds)
            visible = (r["lon"] >= extent[0]) & (r["lon"] <= extent[1]) & (r["lat"] >= extent[2]) & (r["lat"] <= extent[3]) & np.isfinite(z)
            if not visible.any():
                raise ValueError(f"{key}: no valid temperature cells within map extent")
            maps.append((key,z,elon,elat,visible))
        vmin = min(np.nanmin(z[v]) for _,z,_,_,v in maps); vmax = max(np.nanmax(z[v]) for _,z,_,_,v in maps)
        fig, axes = plt.subplots(1,2,figsize=(14,6),subplot_kw={"projection":ccrs.PlateCarree()}, constrained_layout=True)
        for ax, (key,z,elon,elat,_) in zip(axes,maps):
            r=records[key]
            mesh=ax.pcolormesh(elon,elat,z,transform=ccrs.PlateCarree(), shading="flat", edgecolors="black", linewidth=.25, vmin=vmin,vmax=vmax,cmap="coolwarm")
            ax.set_extent(extent,crs=ccrs.PlateCarree()); ax.coastlines(); ax.gridlines(draw_labels=True, alpha=.3)
            ax.plot(cfg["longitude"],cfg["latitude"],"k*",markersize=9,transform=ccrs.PlateCarree(),label="Requested location")
            i,j=r["iy"],r["ix"]
            ax.plot(elon[[i,i,i+1,i+1,i],[j,j+1,j+1,j,j]],elat[[i,i,i+1,i+1,i],[j,j+1,j+1,j,j]],color="lime",linewidth=2,transform=ccrs.PlateCarree(),label="Selected cell")
            ax.set_title(labels[key]); ax.legend(loc="best")
        fig.colorbar(mesh,ax=axes,label="2 m temperature (°C)",shrink=.8)
        fig.suptitle(f"Native grid: {mt.tz_convert(tz)}")
        save(fig,"temperature_native_grid")
    finally:
        for ds in datasets.values():
            ds.close()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
