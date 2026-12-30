# Databricks notebook source

# Import libraries and define configuration

import re

from pyspark.sql import functions as F
from pyspark.sql import types as T


CATALOG = "workspace"

SCHEMA = "flight_delay_prediction_v2"

DATABASE = f"{CATALOG}.{SCHEMA}"

RAW_VOLUME_PATH = (
    f"/Volumes/{CATALOG}/{SCHEMA}/raw_files"
)

PROCESSED_FILES_TABLE = (
    f"{DATABASE}.processed_files"
)

BRONZE_TABLE = (
    f"{DATABASE}.bronze_flights"
)

print(f"Raw volume: {RAW_VOLUME_PATH}")
print(f"Tracking table: {PROCESSED_FILES_TABLE}")
print(f"Bronze table: {BRONZE_TABLE}")


# COMMAND ----------

# Create the processed-file tracking table

spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {PROCESSED_FILES_TABLE}
    (
        source_file STRING NOT NULL,
        source_path STRING NOT NULL,
        file_size_bytes BIGINT NOT NULL,
        modification_time_ms BIGINT NOT NULL,
        rows_ingested BIGINT NOT NULL,
        processed_at TIMESTAMP NOT NULL
    )
    USING DELTA
""")

print("Processed-file tracking table ready.")


# COMMAND ----------

# Discover available monthly flight data files

filename_pattern = re.compile(
    r"^flights_2025_(0[1-9]|1[0-2])\.csv$"
)

available_files = dbutils.fs.ls(RAW_VOLUME_PATH)

file_records = []

for file in available_files:

    if not filename_pattern.fullmatch(file.name):
        print(f"Skipping unexpected file: {file.name}")
        continue

    file_records.append(
        (
            file.name,
            f"{RAW_VOLUME_PATH}/{file.name}",
            int(file.size),
            int(file.modificationTime)
        )
    )

if not file_records:
    raise RuntimeError(
        "No valid monthly flight CSV files were found."
    )

print(f"Discovered {len(file_records)} flight CSV files.")


# COMMAND ----------

# Convert discovered file metadata into a Spark DataFrame

file_schema = T.StructType([
    T.StructField(
        "source_file",
        T.StringType(),
        False
    ),
    T.StructField(
        "source_path",
        T.StringType(),
        False
    ),
    T.StructField(
        "file_size_bytes",
        T.LongType(),
        False
    ),
    T.StructField(
        "modification_time_ms",
        T.LongType(),
        False
    )
])

discovered_files_df = spark.createDataFrame(
    file_records,
    schema=file_schema
)

discovered_files_df.select(
    "source_file",
    "file_size_bytes",
    "modification_time_ms"
).orderBy(
    "source_file"
).show(truncate=False)


# COMMAND ----------

# Load and validate existing processed-file records

processed_files_df = spark.table(
    PROCESSED_FILES_TABLE
)

duplicate_records_df = (
    processed_files_df
    .groupBy("source_file")
    .count()
    .filter(F.col("count") > 1)
)

if duplicate_records_df.count() > 0:

    duplicate_records_df.show(truncate=False)

    raise RuntimeError(
        "Duplicate entries found in the "
        "processed-file tracking table."
    )

print(
    f"Previously processed files: "
    f"{processed_files_df.count()}"
)


# COMMAND ----------

# Detect previously processed files that have changed

changed_files_df = (
    discovered_files_df.alias("incoming")
    .join(
        processed_files_df.alias("processed"),
        on="source_file",
        how="inner"
    )
    .filter(
        (
            F.col("incoming.file_size_bytes")
            != F.col("processed.file_size_bytes")
        )
        |
        (
            F.col("incoming.modification_time_ms")
            != F.col("processed.modification_time_ms")
        )
    )
    .select("source_file")
)

if changed_files_df.count() > 0:

    changed_files_df.show(truncate=False)

    raise RuntimeError(
        "Previously processed source files have changed. "
        "Review these files before continuing ingestion."
    )

print("No changed previously processed files detected.")


# COMMAND ----------

# Identify files that have not yet been processed

pending_files_df = (
    discovered_files_df.join(
        processed_files_df.select("source_file"),
        on="source_file",
        how="left_anti"
    )
    .orderBy("source_file")
)

pending_file_count = pending_files_df.count()

print(f"Files pending ingestion: {pending_file_count}")

pending_files_df.select(
    "source_file",
    "file_size_bytes"
).show(truncate=False)

if pending_file_count == 0:
    print("No new files require ingestion.")

print("File discovery and tracking checks complete.")