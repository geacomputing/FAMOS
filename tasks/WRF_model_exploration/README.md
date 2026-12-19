# WRF model exploration

## Nested WRF domains

![Reference illustration of the three nested WRF domains](plots/wrf_nested_domains.png)

The original reference illustration is expected at `plots/wrf_nested_domains.png`. It depicts D01 (50 km), D02 (10 km) and D03 (2 km, Cyprus). It is a reference from the author's published post, not a validated output of this workflow. The original image and publication URL are to be supplied by the author; preserve the image unchanged. This specific image is exempted from the plot ignore rule.

## Run

Put the two original files in `input_data/` as `wrf_cyi.nc` and `wrf_dom.nc`, or change the two filename constants at the top of `process_data.py`. No data are downloaded. Activate the existing environment and run from this directory:

```bash
conda activate wrf
python process_data.py
```

The existing `wrf` environment was inspected and contains numpy, pandas, xarray, netCDF4, matplotlib, cartopy and pyproj. Cartopy may need its standard Natural Earth coastline data available locally on first use. Input files are required; errors identify missing files or unsupported conventions. Metadata are written under `metadata/`, extracted series and reports under `output_data/`, and figures under `plots/`. Input datasets and generated outputs are Git-ignored.

## Configuration

Edit `config.json`:

- `latitude`, `longitude`: requested WGS84 location in degrees; defaults to Limassol.
- `start_date`, `end_date`: inclusive timestamps for the series, or null for all. Naive values are interpreted in the selected timezone. UTC offsets may be supplied explicitly. Ambiguous or nonexistent local times are rejected.
- `timezone`: `UTC` or `Asia/Nicosia`. CSV timestamps and plots use this timezone, including daylight-saving changes. NetCDF timestamps are UTC.
- `map_timestamp`: exact timestamp common to both inputs, interpreted as above, or null to use the first exact common timestamp. No temporal interpolation or nearest-time substitution occurs. This selection is independent of the series date range.
- `map_extent`: west, east, south, north in degrees; shared by both maps.
- `map_variable`: currently only `temperature_2m`.
- `dpi`: plot resolution; `output_formats`: any of `png`, `pdf`, `svg`, `csv`, `netcdf`.
- `wind_reference`: independently specify `grid` or `earth` for each input. The default assumes native WRF U10/V10 are grid-relative. **Verify this against each file's metadata and provenance before interpreting results**; an earth-relative input declared grid-relative would be rotated twice.
- `calm_threshold_m_s`: direction is missing at or below this speed, default 0.1 m/s.

## Scientific method and limitations

Each file is processed independently. The nearest mass-grid point is selected using WGS84 geodesic distance; timestamps and fields are never interpolated. The report lists requested and selected coordinates, distance, min/max timestamp interval, and median adjacent point spacing in kilometres and approximate degrees along each native axis. Degree spacing is the Euclidean difference of geographic longitude and latitude; it is descriptive, not a distance conversion. The reported measured spacing, rather than the illustration, determines whether a model is approximately 2 km.

Native `U10` and `V10` are expected at mass points in m/s. `COSALPHA` and `SINALPHA` must be available. Grid-relative winds rotate as `east = U*cos - V*sin`, `north = U*sin + V*cos`; the inverse is used when input is configured earth-relative. Coefficient normalization, rotation speed preservation and the geographic bearing of the native X axis are checked. Direction is `(270 - atan2(north,east) in degrees) mod 360`, i.e. direction **from** which wind blows, and is undefined for calm winds. These checks do not prove the configured input wind reference; inspect the original file documentation. Grid-relative components from different grids describe different axes.

`T2` is converted from kelvin or recognized Celsius units. `RH2` is used when supplied in percent or as a fraction. Otherwise RH is derived from WRF `Q2` water-vapour mixing ratio and `PSFC` pressure: vapour pressure `e = PSFC * Q2 / (0.622 + Q2)`, saturation vapour pressure `es = 611.2 * exp(17.67*T_C/(T_C+243.5))` Pa, and RH `100*e/es`. The formula uses saturation over liquid water and values are not clipped; verify applicability for the actual datasets. Invalid negative moisture or pressure becomes missing. Input fill values are decoded; missing values propagate.

The map uses mass-grid centres transformed into the native WRF projected coordinates. Cell edges are inferred as midpoints between centres, with half-spacing extrapolation at the domain boundary, then transformed back to geographic coordinates. This represents projected native grid geometry rather than a regular latitude–longitude raster, but inferred outer boundaries are not independently supplied cell vertices. The implementation supports WRF Lambert conformal, polar stereographic and Mercator projections (`MAP_PROJ` 1–3), validates projected rectilinearity, and stops for unsupported projections or grids. Both panels use the same extent and colour scale, with no spatial smoothing. Coastlines and cell outlines are overlays.

The processor currently expects standard WRF surface names `XLAT`, `XLONG`, `T2`, `U10`, `V10`, `COSALPHA`, `SINALPHA`, `RH2` or `Q2` and `PSFC`, and WRF `Times` or decoded CF datetime coordinates. Alternate latitude names are accepted. Surface fields must be on the mass grid; staggered surface variables or nonstandard variables are rejected rather than silently destaggered. Other file-specific conventions, time-varying coordinates, alternative projections, humidity definitions or unit spellings may require adaptation after inspecting the real files. Metadata files include all available raw global and variable attributes; unavailable requested fields are explicitly marked. Native files and the reference image have not yet been provided, so results and scientific validity remain unverified.
