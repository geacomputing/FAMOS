#!/usr/bin/env python3
# Marco Miani
# Special Research Scientist | Physical Oceanography
# Oceanography Center
# University of Cyprus
"""Package the latest outputs, source downloads, and executable workflow."""

import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    config = json.loads((ROOT / "config.json").read_text())
    out = ROOT / config["paths"]["output"]
    metadata = json.loads((out / "metadata.txt").read_text())
    archive = out / "metocean_results.zip"
    staging = out / "metocean_results.zip.tmp"

    # Only include raw files used in this run. This excludes obsolete downloads,
    # partial files, credentials, and other unrelated contents of the data tree.
    files = []
    for item in metadata["downloaded_files"]:
        # Prefer the portable archive layout if this bundle was unpacked.
        name = Path(item["path"]).name
        candidates = [
            ROOT / "data" / "raw" / name,
            ROOT / config["paths"]["data"] / "raw" / name,
            Path(item["path"]),
        ]
        raw = next((p for p in candidates if p.exists()), candidates[-1])
        if sha256(raw) != item["sha256"]:
            raise ValueError(f"Source file changed since extraction: {raw}")
        files.append((raw, f"data/raw/{raw.name}"))
    for name in (
        "metocean_hourly.csv",
        "metocean_hourly.nc",
        "metadata.txt",
        "atmosphere.png",
        "wind.png",
        "sea_state.png",
    ):
        files.append((out / name, f"output/{name}"))
    for name in (
        "config.json",
        "README.md",
        "RESEARCH.md",
        "requirements.txt",
        "process_data.py",
        "download_cds.py",
        "download_marine.py",
        "generate_plots.py",
        "package_results.py",
        "test_process_data.py",
    ):
        files.append((ROOT / name, name))
    if len({name for _, name in files}) != len(files):
        raise ValueError("Archive paths are not unique")

    # Record checksums inside the archive, then atomically replace an older ZIP
    # only after the new ZIP passes its own CRC checks.
    manifest = {name: sha256(path) for path, name in files}
    with zipfile.ZipFile(
        staging, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for path, name in files:
            z.write(path, name)
        z.writestr("SHA256SUMS.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(staging) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f"Archive verification failed: {bad}")
    staging.replace(archive)
    print(f"Wrote {archive}")


if __name__ == "__main__":
    main()
