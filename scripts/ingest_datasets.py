"""Download and perform basic integrity/schema checks on CardioRisk datasets.

The GitHub Actions workflow uploads these raw files to R2. This script never
reads or prints credentials. Raw data is deliberately kept out of Git.
"""
from __future__ import annotations

import os
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

DATA_DIR = Path(os.getenv("DATA_DIR", "data/raw"))

# Direct source links. If a provider changes its URL or access policy, update
# the URL here after reviewing the dataset provenance.
SOURCES = {
    "framingham/framingham.csv": (
        "https://zenodo.org/records/17971405/files/framingham.csv?download=1"
    ),
    "uci/heart+disease.zip": (
        "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
    ),
    "brfss/LLCP2020ASC.zip": (
        "https://www.cdc.gov/brfss/annual_data/2020/files/LLCP2020ASC.zip"
    ),
}


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Already downloaded: {destination}")
        return

    request = Request(url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36", "Accept": "application/zip,application/octet-stream,*/*", "Referer": "https://www.cdc.gov/brfss/annual_data/annual_2020.html"})
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        with urlopen(request, timeout=120) as response, partial.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if partial.stat().st_size < 100:
            raise RuntimeError(f"Downloaded file is unexpectedly small: {destination}")
        partial.replace(destination)
        print(f"Downloaded {destination} ({destination.stat().st_size:,} bytes)")
    finally:
        partial.unlink(missing_ok=True)


def validate_zip(path: Path, expected_member: str | None = None) -> None:
    if not zipfile.is_zipfile(path):
        raise RuntimeError(f"Not a valid ZIP archive: {path}")
    with zipfile.ZipFile(path) as archive:
        corrupt = archive.testzip()
        if corrupt:
            raise RuntimeError(f"Corrupt ZIP member {corrupt!r} in {path}")
        names = archive.namelist()
        if not names:
            raise RuntimeError(f"ZIP archive is empty: {path}")
        if expected_member and not any(expected_member.lower() in n.lower() for n in names):
            raise RuntimeError(
                f"Expected file containing {expected_member!r} was not found in {path}"
            )
    print(f"ZIP integrity passed: {path}")


def main() -> None:
    for relative_path, url in SOURCES.items():
        download(url, DATA_DIR / relative_path)

    # Validate the Framingham file header and target before uploading.
    import pandas as pd

    framingham_path = DATA_DIR / "framingham" / "framingham.csv"
    sample = pd.read_csv(framingham_path, nrows=5)
    if "TenYearCHD" not in sample.columns:
        raise RuntimeError(
            "The retrieved Framingham CSV does not expose TenYearCHD. "
            "Stop ingestion and review the source and target mapping."
        )
    if len(sample.columns) < 5:
        raise RuntimeError("Framingham CSV has an unexpectedly small schema.")

    validate_zip(DATA_DIR / "uci" / "heart+disease.zip")
    validate_zip(
        DATA_DIR / "brfss" / "LLCP2020ASC.zip",
        expected_member="LLCP2020",
    )

    print("All three source datasets passed initial checks.")


if __name__ == "__main__":
    main()
