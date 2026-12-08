"""Download and validate CardioRisk source datasets before R2 upload.

Raw data stays outside Git. A failure in the optional BRFSS source must not
block the two independently validated datasets from being uploaded.
"""
from __future__ import annotations

import os
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

DATA_DIR = Path(os.getenv("DATA_DIR", "data/raw"))

SOURCES = {
    "framingham/framingham.csv": (
        "https://zenodo.org/records/17971405/files/framingham.csv?download=1"
    ),
    "uci/heart+disease.zip": (
        "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
    ),
}

# University of Montana public-data mirror of CDC's 2020 BRFSS SAS transport
# file. The original CDC download endpoint returned HTTP 403 in Actions.
BRFSS_SOURCE = (
    "https://topofire.dbs.umt.edu/public_data/federal_public_datasets/"
    "CDC%20Behavioral%20Risk%20Factor%20Surveillance%20System%20/"
    "2020%20Annual%20Survey%20Data/Data%20Files/LLCP2020.XPT%20"
)


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Already downloaded: {destination}")
        return

    request = Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; CardioRiskDatasetIngestion/1.0)",
            "Accept": "application/octet-stream,*/*",
        },
    )
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        with urlopen(request, timeout=180) as response, partial.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if partial.stat().st_size < 100:
            raise RuntimeError(f"Downloaded file is unexpectedly small: {destination}")
        partial.replace(destination)
        print(f"Downloaded {destination} ({destination.stat().st_size:,} bytes)")
    finally:
        partial.unlink(missing_ok=True)


def validate_zip(path: Path) -> None:
    if not zipfile.is_zipfile(path):
        raise RuntimeError(f"Not a valid ZIP archive: {path}")
    with zipfile.ZipFile(path) as archive:
        corrupt = archive.testzip()
        if corrupt:
            raise RuntimeError(f"Corrupt ZIP member {corrupt!r} in {path}")
        if not archive.namelist():
            raise RuntimeError(f"ZIP archive is empty: {path}")
    print(f"ZIP integrity passed: {path}")


def validate_framingham(path: Path) -> None:
    import pandas as pd

    sample = pd.read_csv(path, nrows=5)
    if "TenYearCHD" not in sample.columns or len(sample.columns) < 5:
        raise RuntimeError("Framingham CSV failed the expected TenYearCHD schema check.")
    print(f"Framingham schema passed: {len(sample.columns)} columns")


def validate_xpt(path: Path) -> None:
    # SAS XPORT files begin with the fixed-width library header record.
    with path.open("rb") as stream:
        header = stream.read(512)
    if b"LIBRARY HEADER RECORD" not in header:
        raise RuntimeError(f"File does not have a valid SAS XPORT header: {path}")
    print(f"SAS XPORT header passed: {path}")


def main() -> None:
    framingham = DATA_DIR / "framingham" / "framingham.csv"
    uci = DATA_DIR / "uci" / "heart+disease.zip"
    brfss = DATA_DIR / "brfss" / "LLCP2020.XPT"

    # These two sources have already downloaded successfully in the prior runs.
    download(SOURCES["framingham/framingham.csv"], framingham)
    validate_framingham(framingham)

    download(SOURCES["uci/heart+disease.zip"], uci)
    validate_zip(uci)

    # BRFSS is attempted independently: its failure must not prevent uploading
    # the validated Framingham and UCI files.
    try:
        download(BRFSS_SOURCE, brfss)
        validate_xpt(brfss)
    except Exception as exc:
        brfss.unlink(missing_ok=True)
        print(f"::warning::BRFSS not ready for upload: {type(exc).__name__}: {exc}")

    print("Required dataset validation passed. Upload every validated file found in data/raw.")


if __name__ == "__main__":
    main()
