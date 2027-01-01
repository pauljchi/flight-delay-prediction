import csv
import hashlib
import json

from datetime import datetime, timezone
from pathlib import Path

import requests


# Define project paths and source configuration

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REFERENCE_DIR = PROJECT_ROOT / "data" / "reference"

MANIFEST_DIR = PROJECT_ROOT / "data_manifest"

AIRPORTS_PATH = REFERENCE_DIR / "airports.csv"

MANIFEST_PATH = MANIFEST_DIR / "airports.json"

SOURCE_URL = (
    "https://davidmegginson.github.io/"
    "ourairports-data/airports.csv"
)

CHUNK_SIZE = 1024 * 1024

REQUIRED_COLUMNS = {
    "id",
    "ident",
    "name",
    "type",
    "latitude_deg",
    "longitude_deg",
    "elevation_ft",
    "iso_country",
    "iso_region",
    "municipality",
    "iata_code",
    "icao_code"
}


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


# Validate the downloaded airport CSV

def validate_csv(file_path):

    with file_path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        available_columns = set(
            reader.fieldnames or []
        )

        missing_columns = (
            REQUIRED_COLUMNS - available_columns
        )

        if missing_columns:

            raise ValueError(
                f"Missing required airport columns: "
                f"{sorted(missing_columns)}"
            )

        row_count = sum(
            1 for _ in reader
        )

    if row_count == 0:

        raise ValueError(
            "The airport dataset contains no records."
        )

    return row_count


# Download the airport reference dataset

def download_airports():

    temporary_path = AIRPORTS_PATH.with_suffix(
        ".csv.part"
    )

    try:

        with requests.get(
            SOURCE_URL,
            stream=True,
            timeout=(10, 120)
        ) as response:

            response.raise_for_status()

            with temporary_path.open("wb") as file:

                for chunk in response.iter_content(
                    chunk_size=CHUNK_SIZE
                ):

                    if chunk:
                        file.write(chunk)

        row_count = validate_csv(
            temporary_path
        )

        temporary_path.replace(
            AIRPORTS_PATH
        )

        return row_count

    finally:

        temporary_path.unlink(
            missing_ok=True
        )


# Save the reference dataset manifest

def save_manifest(row_count):

    record = {
        "dataset": "OurAirports",
        "source_url": SOURCE_URL,
        "filename": AIRPORTS_PATH.name,
        "file_size_bytes": AIRPORTS_PATH.stat().st_size,
        "sha256": calculate_sha256(AIRPORTS_PATH),
        "row_count": row_count,
        "recorded_at_utc": datetime.now(
            timezone.utc
        ).isoformat()
    }

    temporary_path = MANIFEST_PATH.with_suffix(
        ".json.part"
    )

    try:

        with temporary_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(record, file, indent=4)

            file.write("\n")

        temporary_path.replace(MANIFEST_PATH)

    finally:

        temporary_path.unlink(
            missing_ok=True
        )

    return record


# Execute the airport data acquisition workflow

def main():

    REFERENCE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MANIFEST_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if AIRPORTS_PATH.exists() and MANIFEST_PATH.exists():

        with MANIFEST_PATH.open(
            "r",
            encoding="utf-8"
        ) as file:

            existing_manifest = json.load(file)

        current_sha256 = calculate_sha256(
            AIRPORTS_PATH
        )

        if current_sha256 != existing_manifest["sha256"]:

            raise RuntimeError(
                "Existing airport dataset does not match "
                "its recorded SHA-256 hash."
            )

        row_count = validate_csv(
            AIRPORTS_PATH
        )

        print("Using existing airport reference snapshot.")

        print(f"Airport records: {row_count:,}")

        return

    print("Downloading airport reference data...")

    row_count = download_airports()

    manifest = save_manifest(row_count)

    print(f"Airport records: {manifest['row_count']:,}")

    print(
        f"File size: "
        f"{manifest['file_size_bytes']:,} bytes"
    )

    print(f"SHA-256: {manifest['sha256']}")

    print("Airport reference acquisition complete.")


if __name__ == "__main__":

    main()