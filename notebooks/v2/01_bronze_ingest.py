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

# COMMAND ----------

# Define the required Bronze source columns

SOURCE_COLUMNS = [
    "Year",
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "FlightDate",
    "Reporting_Airline",
    "Flight_Number_Reporting_Airline",
    "OriginAirportID",
    "Origin",
    "DestAirportID",
    "Dest",
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
    "ArrDelay",
    "ArrDel15",
    "Cancelled",
    "Diverted"
]

source_column_definitions = ",\n".join(
    f"`{column}` STRING"
    for column in SOURCE_COLUMNS
)


# COMMAND ----------

# Create the Bronze Delta table

spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {BRONZE_TABLE}
    (
        {source_column_definitions},
        source_file STRING NOT NULL,
        source_path STRING NOT NULL,
        ingested_at TIMESTAMP NOT NULL
    )
    USING DELTA
""")

print(f"Bronze table ready: {BRONZE_TABLE}")


# COMMAND ----------

# Define the function for reading a source CSV

def read_source_file(file_record):

    raw_df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "false")
        .option("enforceSchema", "false")
        .option("mode", "FAILFAST")
        .csv(file_record["source_path"])
    )

    missing_columns = [
        column
        for column in SOURCE_COLUMNS
        if column not in raw_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns in "
            f"{file_record['source_file']}: "
            f"{missing_columns}"
        )

    bronze_df = (
        raw_df
        .select(*SOURCE_COLUMNS)
        .withColumn(
            "source_file",
            F.lit(file_record["source_file"])
        )
        .withColumn(
            "source_path",
            F.lit(file_record["source_path"])
        )
        .withColumn(
            "ingested_at",
            F.current_timestamp()
        )
    )

    return bronze_df


# COMMAND ----------

# Define the function for updating processed-file metadata

def record_successful_ingestion(file_record, row_count):

    metadata_df = spark.createDataFrame(
        [
            (
                file_record["source_file"],
                file_record["source_path"],
                file_record["file_size_bytes"],
                file_record["modification_time_ms"],
                row_count
            )
        ],
        schema="""
            source_file STRING,
            source_path STRING,
            file_size_bytes BIGINT,
            modification_time_ms BIGINT,
            rows_ingested BIGINT
        """
    ).withColumn(
        "processed_at",
        F.current_timestamp()
    )

    metadata_df.createOrReplaceTempView(
        "bronze_tracking_record"
    )

    spark.sql(f"""
        MERGE INTO {PROCESSED_FILES_TABLE} AS target

        USING bronze_tracking_record AS source

        ON target.source_file = source.source_file

        WHEN NOT MATCHED THEN
            INSERT *
    """)


# COMMAND ----------

# Ingest pending files incrementally

pending_files = pending_files_df.collect()

new_rows_ingested = 0

new_files_ingested = 0

for file_record in pending_files:

    source_file = file_record["source_file"]

    print(f"\nProcessing: {source_file}")

    bronze_df = read_source_file(file_record)

    expected_rows = bronze_df.count()

    if expected_rows == 0:
        raise RuntimeError(
            f"Source file contains no records: "
            f"{source_file}"
        )

    print(f"Source records: {expected_rows:,}")

    (
        bronze_df.write
        .format("delta")
        .mode("overwrite")
        .option(
            "replaceWhere",
            f"source_file = '{source_file}'"
        )
        .saveAsTable(BRONZE_TABLE)
    )

    actual_rows = (
        spark.table(BRONZE_TABLE)
        .filter(
            F.col("source_file") == source_file
        )
        .count()
    )

    if actual_rows != expected_rows:
        raise RuntimeError(
            f"Row count mismatch for {source_file}. "
            f"Expected {expected_rows}, "
            f"found {actual_rows}."
        )

    print(f"Verified Bronze records: {actual_rows:,}")

    record_successful_ingestion(
        file_record,
        actual_rows
    )

    new_rows_ingested += actual_rows

    new_files_ingested += 1

    print(f"Successfully processed: {source_file}")


print(f"\nNew files ingested: {new_files_ingested}")

print(f"New rows ingested: {new_rows_ingested:,}")


# COMMAND ----------

# Reconcile Bronze records against processed-file metadata

bronze_counts_df = (
    spark.table(BRONZE_TABLE)
    .groupBy("source_file")
    .agg(
        F.count("*").alias("bronze_rows")
    )
)

tracking_counts_df = (
    spark.table(PROCESSED_FILES_TABLE)
    .select(
        "source_file",
        "rows_ingested"
    )
)

reconciliation_df = (
    bronze_counts_df.join(
        tracking_counts_df,
        on="source_file",
        how="full_outer"
    )
    .orderBy("source_file")
)

reconciliation_df.show(truncate=False)

mismatches_df = reconciliation_df.filter(
    F.col("bronze_rows").isNull()
    |
    F.col("rows_ingested").isNull()
    |
    (
        F.col("bronze_rows")
        != F.col("rows_ingested")
    )
)

if mismatches_df.count() > 0:

    mismatches_df.show(truncate=False)

    raise RuntimeError(
        "Bronze and processed-file tracking "
        "records do not reconcile."
    )

total_bronze_records = (
    spark.table(BRONZE_TABLE).count()
)

total_processed_files = (
    spark.table(PROCESSED_FILES_TABLE).count()
)

print(
    f"Total Bronze records: "
    f"{total_bronze_records:,}"
)

print(
    f"Total processed files: "
    f"{total_processed_files}"
)

print("Bronze reconciliation successful.")

print("Incremental Bronze ingestion complete.")

# COMMAND ----------

# Display incremental Bronze execution summary

print("=" * 50)
print("INCREMENTAL BRONZE INGESTION")
print("=" * 50)

print(f"Discovered source files: {len(file_records)}")
print(f"Previously processed files: {total_processed_files - new_files_ingested}")
print(f"Pending files at start: {len(pending_files)}")

print("\nNew files ingested:")

for file_record in pending_files:
    print(f"  {file_record['source_file']}")

print(f"\nNew files ingested: {new_files_ingested}")
print(f"New rows ingested: {new_rows_ingested:,}")
print(f"Total Bronze records: {total_bronze_records:,}")
print(f"Total processed files: {total_processed_files}")

print("\nBronze reconciliation successful.")
print("=" * 50)