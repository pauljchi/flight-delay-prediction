# Databricks notebook source
from pyspark.sql import functions as F

CATALOG = "workspace"
SCHEMA = "flight_delay_prediction"

RAW_TABLE = f"{CATALOG}.{SCHEMA}.flights_raw"
CLEAN_TABLE = f"{CATALOG}.{SCHEMA}.flights_clean"

df_raw = spark.table(RAW_TABLE)

raw_count = df_raw.count()
print("Raw records:", raw_count)

# COMMAND ----------

# Remove duplicate records across retained source fields
duplicate_columns = [
    column
    for column in df_raw.columns
    if column != "ingested_at"
]

df_dedup = df_raw.dropDuplicates(duplicate_columns)

# COMMAND ----------

# Convert strings into appropriate data types
def safe_cast(column_name, data_type):
    return F.expr(
        f"try_cast(trim(`{column_name}`) AS {data_type})"
    )


df_clean = df_dedup.select(
    safe_cast("Year", "INT").alias("year"),
    safe_cast("Month", "INT").alias("month"),
    safe_cast("DayofMonth", "INT").alias("day_of_month"),
    safe_cast("DayOfWeek", "INT").alias("day_of_week"),
    F.coalesce(
        safe_cast("FlightDate", "DATE"),
        F.to_date(
            F.try_to_timestamp(
                F.trim(F.col("FlightDate")),
                F.lit("yyyyMMdd")
            )
        )
    ).alias("flight_date"),

    F.trim(F.col("Reporting_Airline")).alias("airline"),
    F.trim(F.col("Flight_Number_Reporting_Airline")).alias("flight_number"),
    F.trim(F.col("OriginAirportID")).alias("origin_airport_id"),
    F.trim(F.col("DestAirportID")).alias("dest_airport_id"),
    F.trim(F.col("Origin")).alias("origin"),
    F.trim(F.col("Dest")).alias("destination"),

    safe_cast("CRSDepTime", "INT").alias("scheduled_dep_time"),
    safe_cast("CRSArrTime", "INT").alias("scheduled_arr_time"),
    safe_cast("CRSElapsedTime", "DOUBLE").alias("scheduled_duration"),
    safe_cast("Distance", "DOUBLE").alias("distance_miles"),

    safe_cast("ArrDelay", "DOUBLE").alias("arrival_delay"),
    safe_cast("ArrDel15", "DOUBLE").alias("arr_del_15"),
    safe_cast("Cancelled", "DOUBLE").alias("cancelled"),
    safe_cast("Diverted", "DOUBLE").alias("diverted"),

    "source_file",
    "ingested_at"
)

df_clean.printSchema()

# COMMAND ----------

# Define data validation rules
def valid_hhmm(column_name):
    value = F.col(column_name)

    return F.coalesce(
        (
            value.between(0, 2359)
            & (F.pmod(value, F.lit(100)) < 60)
        ) | (value == 2400),
        F.lit(False)
    )


def invalid_binary(column_name):
    value = F.col(column_name)

    return value.isNull() | ~value.isin(0, 1)


def invalid_positive_number(column_name):
    value = F.col(column_name)

    return (
        value.isNull()
        | F.isnan(value)
        | (value <= 0)
        | (value == float("inf"))
    )


# Verify identifying fields
invalid_identity = F.lit(False)

for column_name in [
    "airline",
    "flight_number",
    "origin_airport_id",
    "dest_airport_id",
    "origin",
    "destination"
]:
    value = F.col(column_name)
    invalid_identity = (
        invalid_identity
        | value.isNull()
        | (value == "")
    )

# COMMAND ----------

# Classify each record according to its data quality
df_clean = df_clean.withColumn(
    "quality_status",
    F.when(
        F.col("flight_date").isNull(),
        "invalid_date"
    ).when(
        ~F.col("year").eqNullSafe(F.year("flight_date"))
        | ~F.col("month").eqNullSafe(F.month("flight_date"))
        | ~F.col("day_of_month").eqNullSafe(
            F.dayofmonth("flight_date")
        ),
        "invalid_reporting_period"
    ).when(
        invalid_identity,
        "invalid_identity"
    ).when(
        invalid_binary("cancelled")
        | invalid_binary("diverted"),
        "invalid_status_flag"
    ).when(
        F.col("cancelled") == 1,
        "excluded_cancelled"
    ).when(
        F.col("diverted") == 1,
        "excluded_diverted"
    ).when(
        ~valid_hhmm("scheduled_dep_time")
        | ~valid_hhmm("scheduled_arr_time"),
        "invalid_schedule"
    ).when(
        invalid_positive_number("distance_miles")
        | invalid_positive_number("scheduled_duration"),
        "invalid_numeric_feature"
    ).when(
        F.col("arrival_delay").isNull()
        | F.isnan("arrival_delay")
        | (F.abs(F.col("arrival_delay")) == float("inf"))
        | invalid_binary("arr_del_15"),
        "invalid_label"
    ).when(
        F.col("arr_del_15")
        != (F.col("arrival_delay") >= 15).cast("int"),
        "label_mismatch"
    ).otherwise("eligible")
)

# Assign a classification label only to eligible records
df_clean = df_clean.withColumn(
    "label",
    F.when(
        F.col("quality_status") == "eligible",
        F.col("arr_del_15").cast("int")
    ).otherwise(F.lit(None).cast("int"))
)

# COMMAND ----------

# Write the cleaned and validated Delta table
(
    df_clean.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(CLEAN_TABLE)
)

# COMMAND ----------

# Generate a data quality report
df_saved = spark.table(CLEAN_TABLE)

quality_summary = (
    df_saved.groupBy("quality_status")
    .count()
    .orderBy("quality_status")
)

quality_summary.show(truncate=False)

clean_count = df_saved.count()

eligible_count = df_saved.filter(
    F.col("quality_status") == "eligible"
).count()

print("Original records:", raw_count)
print("Duplicates removed:", raw_count - clean_count)
print("Records retained:", clean_count)
print("ML-eligible records:", eligible_count)

assert eligible_count > 0, "No eligible records remain."

# COMMAND ----------

# Inspect potential conflicts in flight identity
flight_key = [
    "flight_date",
    "airline",
    "flight_number",
    "origin_airport_id",
    "dest_airport_id",
    "scheduled_dep_time"
]

potential_conflicts = (
    df_saved
    .filter(F.col("quality_status") == "eligible")
    .groupBy(*flight_key)
    .count()
    .filter(F.col("count") > 1)
)

print("Potentially conflicting flight keys:")
potential_conflicts.show(10, truncate=False)

print("Data cleaning complete.")