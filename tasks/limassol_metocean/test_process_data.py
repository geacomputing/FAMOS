# Marco Miani
# Special Research Scientist | Physical Oceanography
# Oceanography Center
# University of Cyprus
import unittest
import tempfile
from pathlib import Path
from datetime import datetime, timezone
from unittest.mock import patch
import numpy as np
import pandas as pd
import xarray as xr
import process_data as p


class WorkflowTests(unittest.TestCase):
    def test_calendar_window_handles_dst(self):
        c, _, _ = p.load_config()
        c.update(
            start_date="2026-03-29",
            end_date="2026-03-29",
            time_reference="Asia/Nicosia",
            offset_before_days=0,
            offset_after_days=0,
        )
        with patch.object(p.json, "loads", return_value=c):
            _, _, window = p.load_config()
        self.assertEqual((window[1] - window[0]).total_seconds(), 23 * 3600)

    def test_missing_hour_is_rejected(self):
        times = pd.date_range("2026-11-26", periods=3, freq="h")
        ds = xr.Dataset(coords={"time": times[[0, 2]]})
        with self.assertRaisesRegex(ValueError, "missing 1 hours"):
            p.check_time(ds, times, "test")

    def test_nearest_valid_point_skips_missing_sea_cell(self):
        t = pd.date_range("2026-11-26", periods=2, freq="h")
        data = np.array([[[np.nan, 2.0], [3.0, 4.0]], [[np.nan, 2.0], [3.0, 4.0]]])
        ds = xr.Dataset(
            {"v": (("time", "latitude", "longitude"), data)},
            coords={"time": t, "latitude": [0.0, 1.0], "longitude": [0.0, 1.0]},
        )
        _, lat, lon, dist = p.nearest(ds, ["v"], 0.1, 0.1, "test")
        self.assertEqual((lat, lon), (1.0, 0.0))
        self.assertGreater(dist, 0)

    def test_unit_validation_fails_closed(self):
        ds = xr.Dataset({"tp": ("time", [1.0], {"units": "kg m-2"})})
        with self.assertRaisesRegex(ValueError, "Unexpected units"):
            p.units(ds, {"tp": {"m"}})

    def test_output_conversions_and_precipitation_interval(self):
        times = pd.date_range("2026-11-26", periods=2, freq="h")
        coords = {"time": times, "latitude": [34.5], "longitude": [33.0]}

        def make_var(value, unit):
            return (
                ("time", "latitude", "longitude"),
                np.full((2, 1, 1), value),
                {"units": unit},
            )

        atm = xr.Dataset(
            {
                name: make_var(value, unit)
                for name, value, unit in [
                    ("t2m", 293.15, "K"),
                    ("d2m", 293.15, "K"),
                    ("msl", 101325.0, "Pa"),
                    ("u10", 3.0, "m s-1"),
                    ("v10", 4.0, "m s-1"),
                    ("tp", 0.002, "m"),
                    ("fg10", 8.0, "m s-1"),
                ]
            },
            coords=coords,
        )
        waves = xr.Dataset(
            {
                name: make_var(value, unit)
                for name, value, unit in [
                    ("VHM0", 2.0, "m"),
                    ("VTM02", 5.0, "s"),
                    ("VTPK", 7.0, "s"),
                    ("VMDR", 30.0, "degree"),
                    ("VHM0_SW1", 3.0, "m"),
                    ("VHM0_SW2", 4.0, "m"),
                    ("VHM0_WW", 1.0, "m"),
                    ("VSDX", 0.1, "m/s"),
                    ("VSDY", 0.2, "m/s"),
                ]
            },
            coords=coords,
        )
        start = datetime(2026, 11, 26, tzinfo=timezone.utc)
        end = datetime(2026, 11, 26, 2, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            waves.to_netcdf(path / "marine.nc")
            config = {
                "location": {"name": "test", "latitude": 34.5, "longitude": 33.0},
                "start_date": "2026-11-26",
                "end_date": "2026-11-26",
                "time_reference": "UTC",
                "paths": {"output": str(path)},
            }
            request = {
                "output_directory": d,
                "output_filename": "marine.nc",
                "dataset_id": p.AN,
            }
            with patch.object(p, "open_cds", return_value=atm):
                p.process(config, (start, end), (start, end), [], request, "test")
            with xr.open_dataset(path / "metocean_hourly.nc") as out:
                self.assertAlmostEqual(float(out.precipitation[0]), 2.0)
                self.assertAlmostEqual(float(out.relative_humidity[0]), 100.0)
                self.assertAlmostEqual(float(out.wind_speed[0]), 5.0)
                self.assertAlmostEqual(float(out.significant_swell_height[0]), 5.0)
                self.assertEqual(out.precipitation.attrs["cell_methods"], "time: sum")
                self.assertEqual(out.sizes["time"], 2)
                self.assertEqual(out.time.dims, ("time",))
                self.assertEqual(out.precipitation.dims, ("time",))

    def test_coverage_inclusive_last_hour(self):
        a, b = pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp(
            "2026-01-02", tz="UTC"
        )
        self.assertTrue(p.covers((a, b), a.to_pydatetime(), b.to_pydatetime()))
        self.assertFalse(
            p.covers(
                (a, b), a.to_pydatetime(), (b + pd.Timedelta(hours=1)).to_pydatetime()
            )
        )


if __name__ == "__main__":
    unittest.main()
