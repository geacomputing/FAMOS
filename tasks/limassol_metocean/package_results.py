#!/usr/bin/env python3
# Marco Miani
# Special Research Scientist | Physical Oceanography
# Oceanography Center
# University of Cyprus
"""Package only the requested results, source downloads, and download scripts."""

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
    archive = ROOT / "metocean_results.zip"
    staging = ROOT / "metocean_results.zip.tmp"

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
    # Include the two generated scripts that reproduce the exact API requests.
    # The rest of the repository and development files do not belong in the ZIP.
    for name in ("download_cds.py", "download_marine.py"):
        files.append((ROOT / name, name))
    if len({name for _, name in files}) != len(files):
        raise ValueError("Archive paths are not unique")

    # Replace the previous ZIP only after the newly written archive passes
    # its CRC check. The metadata file already records source SHA-256 hashes.
    with zipfile.ZipFile(
        staging, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for path, name in files:
            z.write(path, name)
    with zipfile.ZipFile(staging) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f"Archive verification failed: {bad}")
    staging.replace(archive)
    print(f"Wrote {archive}")


if __name__ == "__main__":
    main()
