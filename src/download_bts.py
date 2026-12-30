import argparse
import hashlib
import json
import shutil
import zipfile

from datetime import datetime, timezone
from pathlib import Path

import requests


# Define project paths and configuration

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
EXTRACTED_DIR = PROJECT_ROOT / "data" / "extracted"
MANIFEST_DIR = PROJECT_ROOT / "data_manifest"

MANIFEST_PATH = MANIFEST_DIR / "bts_flights.json"

BASE_URL = "https://www.transtats.bts.gov/PREZIP"

YEAR = 2025

CHUNK_SIZE = 1024 * 1024


# Parse command-line arguments

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Download monthly BTS flight performance data."
    )

    parser.add_argument(
        "--months",
        nargs="+",
        type=int,
        choices=range(1, 13),
        required=True,
        help="Months to download, specified as integers from 1 to 12."
    )

    return parser.parse_args()


# Download a ZIP archive

def download_file(url, destination):

    if destination.exists() and zipfile.is_zipfile(destination):
        print(f"Using existing archive: {destination.name}")
        return

    temporary_path = destination.with_suffix(".zip.part")

    print(f"Downloading: {destination.name}")

    try:
        with requests.get(
            url,
            stream=True,
            timeout=(10, 120)
        ) as response:

            response.raise_for_status()

            with temporary_path.open("wb") as output_file:
                for chunk in response.iter_content(
                    chunk_size=CHUNK_SIZE
                ):
                    if chunk:
                        output_file.write(chunk)

        if not zipfile.is_zipfile(temporary_path):
            raise ValueError(
                f"Downloaded file is not a valid ZIP: "
                f"{destination.name}"
            )

        temporary_path.replace(destination)

    finally:
        temporary_path.unlink(missing_ok=True)


# Extract the CSV file from a ZIP archive

def extract_csv(archive_path, csv_path):

    temporary_path = csv_path.with_suffix(".csv.part")

    print(f"Extracting: {csv_path.name}")

    try:
        with zipfile.ZipFile(archive_path, "r") as archive:

            csv_members = [
                member
                for member in archive.infolist()
                if not member.is_dir()
                and member.filename.lower().endswith(".csv")
            ]

            if len(csv_members) != 1:
                raise ValueError(
                    f"Expected exactly one CSV in "
                    f"{archive_path.name}, "
                    f"found {len(csv_members)}."
                )

            with archive.open(csv_members[0]) as source:
                with temporary_path.open("wb") as destination:

                    shutil.copyfileobj(
                        source,
                        destination,
                        length=CHUNK_SIZE
                    )

        temporary_path.replace(csv_path)

    finally:
        temporary_path.unlink(missing_ok=True)


# Calculate a file's SHA-256 hash

def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(CHUNK_SIZE),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


# Load the existing data manifest

def load_manifest():

    if not MANIFEST_PATH.exists():
        return {}

    with MANIFEST_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError(
            "Expected the data manifest to contain a JSON list."
        )

    manifest = {}

    for record in records:

        key = (record["year"], record["month"])

        if key in manifest:
            raise ValueError(
                f"Duplicate month in existing manifest: {key}"
            )

        manifest[key] = record

    return manifest


# Save the updated manifest

def save_manifest(manifest):

    records = sorted(
        manifest.values(),
        key=lambda record: (
            record["year"],
            record["month"]
        )
    )

    temporary_path = MANIFEST_PATH.with_suffix(".json.part")

    try:
        with temporary_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(records, file, indent=4)
            file.write("\n")

        temporary_path.replace(MANIFEST_PATH)

    finally:
        temporary_path.unlink(missing_ok=True)


# Download and document one month of flight data

def process_month(year, month):

    archive_name = (
        "On_Time_Reporting_Carrier_On_Time_"
        f"Performance_1987_present_{year}_{month}.zip"
    )

    csv_name = f"flights_{year}_{month:02d}.csv"

    source_url = f"{BASE_URL}/{archive_name}"

    archive_path = RAW_DIR / archive_name
    csv_path = EXTRACTED_DIR / csv_name

    download_file(source_url, archive_path)
    extract_csv(archive_path, csv_path)

    record = {
        "year": year,
        "month": month,
        "source_url": source_url,
        "archive_name": archive_name,
        "csv_name": csv_name,
        "archive_size_bytes": archive_path.stat().st_size,
        "csv_size_bytes": csv_path.stat().st_size,
        "archive_sha256": calculate_sha256(archive_path),
        "csv_sha256": calculate_sha256(csv_path),
        "recorded_at_utc": datetime.now(
            timezone.utc
        ).isoformat()
    }

    return record


# Execute the data acquisition workflow

def main():

    args = parse_arguments()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()

    print(
        f"Existing manifest records: {len(manifest)}"
    )

    months = sorted(set(args.months))

    for month in months:

        print(f"\nProcessing {YEAR}-{month:02d}")

        record = process_month(YEAR, month)

        key = (YEAR, month)

        manifest[key] = record

        save_manifest(manifest)

        print(f"Completed {YEAR}-{month:02d}")

    print(
        f"\nTotal manifest records: {len(manifest)}"
    )

    print("Data acquisition complete.")


if __name__ == "__main__":
    main()