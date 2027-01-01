# Databricks notebook source

# Import libraries and define configuration

from pyspark.sql import functions as F


CATALOG = "workspace"

SCHEMA = "flight_delay_prediction_v2"

DATABASE = f"{CATALOG}.{SCHEMA}"

BRONZE_TABLE = f"{DATABASE}.bronze_flights"

SILVER_TABLE = f"{DATABASE}.silver_flights"

SILVER_PROCESSED_FILES_TABLE = (
    f"{DATABASE}.silver_processed_files"
)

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


# COMMAND ----------

# Define a deterministic record hashing function

def add_record_hash(df):

    return df.withColumn(
        "record_hash",
        F.sha2(
            F.to_json(
                F.struct(
                    *[
                        F.col(column)
                        for column in SOURCE_COLUMNS
                    ]
                ),
                options={
                    "ignoreNullFields": "false"
                }
            ),
            256
        )
    )


# COMMAND ----------

# Define the normalization and type conversion function

def normalize_columns(df):

    return df.select(

        F.expr(
            "try_cast(Year AS INT)"
        ).alias("year"),

        F.expr(
            "try_cast(Month AS INT)"
        ).alias("month"),

        F.expr(
            "try_cast(DayofMonth AS INT)"
        ).alias("day_of_month"),

        F.expr(
            "try_cast(DayOfWeek AS INT)"
        ).alias("day_of_week"),

        F.coalesce(
            F.expr("try_cast(FlightDate AS DATE)"),
            F.to_date(
                F.try_to_timestamp(
                    F.col("FlightDate"),
                    F.lit("yyyyMMdd")
                )
            )
        ).alias("flight_date"),

        F.trim(
            F.col("Reporting_Airline")
        ).alias("airline"),

        F.trim(
            F.col("Flight_Number_Reporting_Airline")
        ).alias("flight_number"),

        F.expr(
            "try_cast(OriginAirportID AS INT)"
        ).alias("origin_airport_id"),

        F.trim(
            F.col("Origin")
        ).alias("origin"),

        F.expr(
            "try_cast(DestAirportID AS INT)"
        ).alias("dest_airport_id"),

        F.trim(
            F.col("Dest")
        ).alias("destination"),

        F.expr(
            "try_cast(CRSDepTime AS INT)"
        ).alias("scheduled_dep_time"),

        F.expr(
            "try_cast(CRSArrTime AS INT)"
        ).alias("scheduled_arr_time"),

        F.expr(
            "try_cast(CRSElapsedTime AS DOUBLE)"
        ).alias("scheduled_duration"),

        F.expr(
            "try_cast(Distance AS DOUBLE)"
        ).alias("distance_miles"),

        F.expr(
            "try_cast(ArrDelay AS DOUBLE)"
        ).alias("arrival_delay"),

        F.expr(
            "try_cast(ArrDel15 AS DOUBLE)"
        ).alias("arr_del_15"),

        F.expr(
            "try_cast(Cancelled AS DOUBLE)"
        ).alias("cancelled"),

        F.expr(
            "try_cast(Diverted AS DOUBLE)"
        ).alias("diverted"),

        "source_file",
        "source_path",
        "ingested_at",
        "record_hash"

    )


# COMMAND ----------

# Define reusable data validation functions

def valid_condition(condition):

    return F.coalesce(
        condition,
        F.lit(False)
    )


def valid_text(column_name):

    column = F.col(column_name)

    return valid_condition(
        column.isNotNull()
        &
        (F.length(column) > 0)
    )


def valid_finite_number(column_name):

    column = F.col(column_name)

    return valid_condition(
        column.isNotNull()
        &
        (~F.isnan(column))
        &
        (F.abs(column) < F.lit(float("inf")))
    )


def valid_binary_flag(column_name):

    column = F.col(column_name)

    return valid_condition(
        column.isin(0.0, 1.0)
    )


def valid_hhmm(column_name):

    column = F.col(column_name)

    return valid_condition(
        (column == 2400)
        |
        (
            column.between(0, 2359)
            &
            (F.pmod(column, F.lit(100)) < 60)
        )
    )


# COMMAND ----------

# Assign data quality classifications

def classify_record_quality(df):

    valid_reporting_period = valid_condition(
        (F.col("year") == F.year("flight_date"))
        &
        (F.col("month") == F.month("flight_date"))
        &
        (
            F.col("day_of_month")
            == F.dayofmonth("flight_date")
        )
        &
        (
            F.col("day_of_week")
            == F.weekday("flight_date") + 1
        )
    )

    valid_identity = valid_condition(
        valid_text("airline")
        &
        valid_text("flight_number")
        &
        valid_text("origin")
        &
        valid_text("destination")
        &
        (F.col("origin_airport_id") > 0)
        &
        (F.col("dest_airport_id") > 0)
    )

    valid_numeric_features = valid_condition(
        valid_finite_number("scheduled_duration")
        &
        valid_finite_number("distance_miles")
        &
        (F.col("scheduled_duration") > 0)
        &
        (F.col("distance_miles") > 0)
    )

    expected_delay_label = F.when(
        F.col("arrival_delay") >= 15,
        F.lit(1.0)
    ).otherwise(
        F.lit(0.0)
    )

    quality_status = (
        F.when(
            F.col("flight_date").isNull(),
            "invalid_date"
        )
        .when(
            ~valid_reporting_period,
            "invalid_reporting_period"
        )
        .when(
            ~valid_identity,
            "invalid_identity"
        )
        .when(
            ~(
                valid_binary_flag("cancelled")
                &
                valid_binary_flag("diverted")
            ),
            "invalid_status_flag"
        )
        .when(
            F.col("cancelled") == 1,
            "excluded_cancelled"
        )
        .when(
            F.col("diverted") == 1,
            "excluded_diverted"
        )
        .when(
            ~(
                valid_hhmm("scheduled_dep_time")
                &
                valid_hhmm("scheduled_arr_time")
            ),
            "invalid_schedule"
        )
        .when(
            ~valid_numeric_features,
            "invalid_numeric_feature"
        )
        .when(
            ~(
                valid_finite_number("arrival_delay")
                &
                valid_binary_flag("arr_del_15")
            ),
            "invalid_label"
        )
        .when(
            F.col("arr_del_15") != expected_delay_label,
            "label_mismatch"
        )
        .otherwise("eligible")
    )

    return df.withColumn(
        "quality_status",
        quality_status
    )


# COMMAND ----------

# Define the complete Silver transformation pipeline

def transform_bronze_to_silver(bronze_df):

    hashed_df = add_record_hash(bronze_df)

    deduplicated_df = hashed_df.dropDuplicates(
        [
            "source_file",
            "record_hash"
        ]
    )

    normalized_df = normalize_columns(
        deduplicated_df
    )

    classified_df = classify_record_quality(
        normalized_df
    )

    silver_df = classified_df.withColumn(
        "label",
        F.when(
            F.col("quality_status") == "eligible",
            F.col("arr_del_15").cast("int")
        ).otherwise(
            F.lit(None).cast("int")
        )
    )

    return silver_df


# COMMAND ----------

# Define the Bronze processed-file tracking table

BRONZE_PROCESSED_FILES_TABLE = (
    f"{DATABASE}.processed_files"
)


# COMMAND ----------

# Create the Silver Delta table

spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {SILVER_TABLE}
    (
        year INT,
        month INT,
        day_of_month INT,
        day_of_week INT,
        flight_date DATE,
        airline STRING,
        flight_number STRING,
        origin_airport_id INT,
        origin STRING,
        dest_airport_id INT,
        destination STRING,
        scheduled_dep_time INT,
        scheduled_arr_time INT,
        scheduled_duration DOUBLE,
        distance_miles DOUBLE,
        arrival_delay DOUBLE,
        arr_del_15 DOUBLE,
        cancelled DOUBLE,
        diverted DOUBLE,
        source_file STRING NOT NULL,
        source_path STRING NOT NULL,
        ingested_at TIMESTAMP NOT NULL,
        record_hash STRING NOT NULL,
        quality_status STRING NOT NULL,
        label INT
    )
    USING DELTA
""")

print(f"Silver table ready: {SILVER_TABLE}")


# COMMAND ----------

# Create the Silver processed-file tracking table

spark.sql(f"""
    CREATE TABLE IF NOT EXISTS
        {SILVER_PROCESSED_FILES_TABLE}
    (
        source_file STRING NOT NULL,
        bronze_processed_at TIMESTAMP NOT NULL,
        bronze_rows BIGINT NOT NULL,
        silver_rows BIGINT NOT NULL,
        eligible_rows BIGINT NOT NULL,
        processed_at TIMESTAMP NOT NULL
    )
    USING DELTA
""")

print("Silver tracking table ready.")


# COMMAND ----------

# Load and validate Bronze and Silver processing metadata

bronze_tracking_df = spark.table(
    BRONZE_PROCESSED_FILES_TABLE
)

silver_tracking_df = spark.table(
    SILVER_PROCESSED_FILES_TABLE
)

for tracking_df, table_name in [
    (
        bronze_tracking_df,
        BRONZE_PROCESSED_FILES_TABLE
    ),
    (
        silver_tracking_df,
        SILVER_PROCESSED_FILES_TABLE
    )
]:

    duplicates_df = (
        tracking_df
        .groupBy("source_file")
        .count()
        .filter(F.col("count") > 1)
    )

    if duplicates_df.limit(1).count() > 0:

        duplicates_df.show(truncate=False)

        raise RuntimeError(
            f"Duplicate tracking records in {table_name}"
        )

if bronze_tracking_df.count() == 0:
    raise RuntimeError(
        "No successfully ingested Bronze files found."
    )

print(
    f"Bronze processed files: "
    f"{bronze_tracking_df.count()}"
)

print(
    f"Silver processed files: "
    f"{silver_tracking_df.count()}"
)


# COMMAND ----------

# Detect changed or missing previously processed Bronze inputs

changed_bronze_files_df = (
    silver_tracking_df.alias("silver")
    .join(
        bronze_tracking_df.alias("bronze"),
        on="source_file",
        how="left"
    )
    .filter(
        F.col("bronze.processed_at").isNull()
        |
        (
            F.col("silver.bronze_processed_at")
            != F.col("bronze.processed_at")
        )
        |
        (
            F.col("silver.bronze_rows")
            != F.col("bronze.rows_ingested")
        )
    )
    .select("source_file")
)

if changed_bronze_files_df.limit(1).count() > 0:

    changed_bronze_files_df.show(truncate=False)

    raise RuntimeError(
        "Previously processed Bronze inputs "
        "have changed or are missing."
    )

print("Previously processed Bronze inputs validated.")


# COMMAND ----------

# Identify files pending Silver processing

pending_silver_files_df = (
    bronze_tracking_df
    .join(
        silver_tracking_df.select("source_file"),
        on="source_file",
        how="left_anti"
    )
    .select(
        "source_file",
        "rows_ingested"
    )
    .orderBy("source_file")
)

pending_silver_files = (
    pending_silver_files_df.collect()
)

print(
    f"Files pending Silver processing: "
    f"{len(pending_silver_files)}"
)

pending_silver_files_df.show(truncate=False)


# COMMAND ----------

# Define a reusable function to summarize Silver records

def summarize_silver_records(df):

    summary = df.agg(

        F.count("*").alias("silver_rows"),

        F.count(
            F.when(
                F.col("quality_status") == "eligible",
                1
            )
        ).alias("eligible_rows")

    ).first()

    return summary


# COMMAND ----------

# Define the function for recording successful Silver processing

def record_silver_success(
    source_file,
    silver_rows,
    eligible_rows
):

    metadata_df = (
        spark.table(BRONZE_PROCESSED_FILES_TABLE)
        .filter(
            F.col("source_file") == source_file
        )
        .select(
            "source_file",

            F.col("processed_at").alias(
                "bronze_processed_at"
            ),

            F.col("rows_ingested").alias(
                "bronze_rows"
            )
        )
        .withColumn(
            "silver_rows",
            F.lit(silver_rows).cast("long")
        )
        .withColumn(
            "eligible_rows",
            F.lit(eligible_rows).cast("long")
        )
        .withColumn(
            "processed_at",
            F.current_timestamp()
        )
    )

    metadata_df.createOrReplaceTempView(
        "silver_tracking_record"
    )

    spark.sql(f"""
        MERGE INTO
            {SILVER_PROCESSED_FILES_TABLE} AS target

        USING silver_tracking_record AS source

        ON target.source_file = source.source_file

        WHEN NOT MATCHED THEN
            INSERT *
    """)


# COMMAND ----------

# Process pending Bronze files into Silver

new_silver_files = 0

new_silver_rows = 0

new_eligible_rows = 0

for file_record in pending_silver_files:

    source_file = file_record["source_file"]

    expected_bronze_rows = (
        file_record["rows_ingested"]
    )

    print(f"\nProcessing: {source_file}")

    bronze_batch_df = (
        spark.table(BRONZE_TABLE)
        .filter(
            F.col("source_file") == source_file
        )
    )

    actual_bronze_rows = bronze_batch_df.count()

    if actual_bronze_rows != expected_bronze_rows:
        raise RuntimeError(
            f"Bronze row count mismatch for {source_file}."
        )

    silver_batch_df = transform_bronze_to_silver(
        bronze_batch_df
    )

    expected_summary = summarize_silver_records(
        silver_batch_df
    )

    expected_silver_rows = (
        expected_summary["silver_rows"]
    )

    expected_eligible_rows = (
        expected_summary["eligible_rows"]
    )

    if expected_silver_rows == 0:
        raise RuntimeError(
            f"No Silver records produced for {source_file}."
        )

    if expected_silver_rows > actual_bronze_rows:
        raise RuntimeError(
            f"Silver contains more rows than its Bronze input "
            f"for {source_file}."
        )

    print(
        f"Bronze records: {actual_bronze_rows:,}"
    )

    print(
        f"Expected Silver records: "
        f"{expected_silver_rows:,}"
    )

    print(
        f"Eligible records: "
        f"{expected_eligible_rows:,}"
    )

    silver_batch_df.createOrReplaceTempView(
        "silver_source_batch"
    )

    spark.sql(f"""
        MERGE INTO {SILVER_TABLE} AS target

        USING silver_source_batch AS source

        ON target.source_file = source.source_file

        AND target.record_hash = source.record_hash

        WHEN MATCHED THEN
            UPDATE SET *

        WHEN NOT MATCHED THEN
            INSERT *
    """)

    persisted_silver_df = (
        spark.table(SILVER_TABLE)
        .filter(
            F.col("source_file") == source_file
        )
    )

    actual_summary = summarize_silver_records(
        persisted_silver_df
    )

    if (
        actual_summary["silver_rows"]
        != expected_silver_rows
        or
        actual_summary["eligible_rows"]
        != expected_eligible_rows
    ):
        raise RuntimeError(
            f"Silver verification failed for {source_file}."
        )

    record_silver_success(
        source_file,
        expected_silver_rows,
        expected_eligible_rows
    )

    new_silver_files += 1

    new_silver_rows += expected_silver_rows

    new_eligible_rows += expected_eligible_rows

    print(
        f"Silver processing successful: {source_file}"
    )


print(
    f"\nNewly processed Silver files: "
    f"{new_silver_files}"
)

print(
    f"Silver rows processed this run: "
    f"{new_silver_rows:,}"
)

print(
    f"Eligible rows processed this run: "
    f"{new_eligible_rows:,}"
)


# COMMAND ----------

# Reconcile Silver data against processing metadata

silver_counts_df = (
    spark.table(SILVER_TABLE)
    .groupBy("source_file")
    .agg(

        F.count("*").alias("actual_silver_rows"),

        F.count(
            F.when(
                F.col("quality_status") == "eligible",
                1
            )
        ).alias("actual_eligible_rows")

    )
)

silver_reconciliation_df = (
    silver_counts_df
    .join(
        spark.table(
            SILVER_PROCESSED_FILES_TABLE
        ).select(
            "source_file",
            "bronze_rows",
            "silver_rows",
            "eligible_rows"
        ),
        on="source_file",
        how="full_outer"
    )
    .orderBy("source_file")
)

silver_reconciliation_df.show(truncate=False)

silver_mismatches_df = (
    silver_reconciliation_df.filter(

        F.col("actual_silver_rows").isNull()

        |

        F.col("silver_rows").isNull()

        |

        (
            F.col("actual_silver_rows")
            != F.col("silver_rows")
        )

        |

        (
            F.col("actual_eligible_rows")
            != F.col("eligible_rows")
        )

    )
)

if silver_mismatches_df.limit(1).count() > 0:

    silver_mismatches_df.show(truncate=False)

    raise RuntimeError(
        "Silver reconciliation failed."
    )

print("Silver reconciliation successful.")


# COMMAND ----------

# Display the final Silver quality status distribution

(
    spark.table(SILVER_TABLE)
    .groupBy("quality_status")
    .count()
    .orderBy(F.desc("count"))
    .show(truncate=False)
)

print(
    f"Total Silver records: "
    f"{spark.table(SILVER_TABLE).count():,}"
)

print(
    f"Total Silver processed files: "
    f"{spark.table(SILVER_PROCESSED_FILES_TABLE).count()}"
)

print("Incremental Silver processing complete.")

# COMMAND ----------

# Display incremental Silver execution summary

total_summary = spark.table(
    SILVER_PROCESSED_FILES_TABLE
).agg(
    F.count("*").alias("total_files"),
    F.sum("silver_rows").alias("total_silver_rows"),
    F.sum("eligible_rows").alias("total_eligible_rows")
).first()

total_silver_files = total_summary["total_files"]

print("=" * 50)
print("INCREMENTAL SILVER PROCESSING")
print("=" * 50)

print(f"Previously processed files: {total_silver_files - new_silver_files}")
print(f"Pending files at start: {len(pending_silver_files)}")

print("\nNew source files:")

for file_record in pending_silver_files:
    print(f"  {file_record['source_file']}")

print(f"\nNew files processed: {new_silver_files}")
print(f"New Silver rows: {new_silver_rows:,}")
print(f"New eligible rows: {new_eligible_rows:,}")

print(f"Total Silver records: {total_summary['total_silver_rows']:,}")
print(f"Total eligible records: {total_summary['total_eligible_rows']:,}")
print(f"Total processed files: {total_silver_files}")

print("\nSilver reconciliation successful.")
print("=" * 50)