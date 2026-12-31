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

# Preview Silver transformations using January 2025

preview_source_file = "flights_2025_01.csv"

bronze_preview_df = (
    spark.table(BRONZE_TABLE)
    .filter(
        F.col("source_file") == preview_source_file
    )
)

silver_preview_df = transform_bronze_to_silver(
    bronze_preview_df
)

print("Bronze source records:")
print(f"{bronze_preview_df.count():,}")

print("\nSilver records after exact deduplication:")
print(f"{silver_preview_df.count():,}")

print("\nSilver quality status distribution:")

(
    silver_preview_df
    .groupBy("quality_status")
    .count()
    .orderBy(F.desc("count"))
    .show(truncate=False)
)

print("\nEligible records:")

eligible_count = (
    silver_preview_df
    .filter(
        F.col("quality_status") == "eligible"
    )
    .count()
)

print(f"{eligible_count:,}")


# COMMAND ----------

# Verify the relationship between quality status and labels

(
    silver_preview_df
    .groupBy(
        "quality_status",
        "label"
    )
    .count()
    .orderBy(
        "quality_status",
        "label"
    )
    .show(truncate=False)
)

print("Sample Silver records:")

silver_preview_df.select(
    "flight_date",
    "airline",
    "origin",
    "destination",
    "arrival_delay",
    "quality_status",
    "label",
    "record_hash"
).show(
    5,
    truncate=False
)

print("Silver transformation preview complete.")