import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
EXTRACTED_DIR = PROJECT_ROOT / "data" / "extracted"
MANIFEST_DIR = PROJECT_ROOT / "data_manifest"

BASE_URL = "https://www.transtats.bts.gov/PREZIP"

YEAR = 2025
MONTHS = [1, 2, 3]


def calculate_sha256(file_path):
    hasher = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


def download_file(url, destination):
    if destination.exists() and zipfile.is_zipfile(destination):
        print(f"Already downloaded: {destination.name}")
        return

    temporary_file = destination.with_suffix(".part")

    print(f"Downloading: {destination.name}")

    with requests.get(
        url, stream=True, timeout=(10, 120)
    ) as response:
        response.raise_for_status()

        with open(temporary_file, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)

    if not zipfile.is_zipfile(temporary_file):
        raise ValueError("Downloaded file is not a valid ZIP archive.")

    temporary_file.replace(destination)


def extract_csv(zip_path, destination):
    with zipfile.ZipFile(zip_path, "r") as archive:
        csv_files = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if len(csv_files) != 1:
            raise ValueError(
                f"Expected one CSV file, found {len(csv_files)}."
            )

        temporary_file = destination.with_suffix(".part")

        with archive.open(csv_files[0]) as source:
            with open(temporary_file, "wb") as target:
                shutil.copyfileobj(source, target)

        temporary_file.replace(destination)

    print(f"Extracted: {destination.name}")


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    manifest = []

    for month in MONTHS:
        zip_name = (
            "On_Time_Reporting_Carrier_On_Time_Performance_"
            f"1987_present_{YEAR}_{month}.zip"
        )

        url = f"{BASE_URL}/{zip_name}"

        zip_path = RAW_DIR / zip_name
        csv_path = EXTRACTED_DIR / f"flights_{YEAR}_{month:02d}.csv"

        download_file(url, zip_path)
        extract_csv(zip_path, csv_path)

        manifest.append({
            "year": YEAR,
            "month": month,
            "source_url": url,
            "archive_name": zip_path.name,
            "csv_name": csv_path.name,
            "archive_size_bytes": zip_path.stat().st_size,
            "csv_size_bytes": csv_path.stat().st_size,
            "archive_sha256": calculate_sha256(zip_path),
            "csv_sha256": calculate_sha256(csv_path),
            "recorded_at_utc": datetime.now(timezone.utc).isoformat()
        })

    manifest_path = MANIFEST_DIR / "bts_flights.json"

    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    print(f"Manifest saved: {manifest_path.name}")
    print("Data acquisition complete.")


if __name__ == "__main__":
    main()