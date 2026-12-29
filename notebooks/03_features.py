# Databricks notebook source
import math

from pyspark.sql import functions as F

CATALOG = "workspace"
SCHEMA = "flight_delay_prediction"

CLEAN_TABLE = f"{CATALOG}.{SCHEMA}.flights_clean"
FEATURES_TABLE = f"{CATALOG}.{SCHEMA}.flight_features"
SUMMARY_TABLE = f"{CATALOG}.{SCHEMA}.flight_summary"

df_clean = spark.table(CLEAN_TABLE)

# COMMAND ----------

# Retain records eligible for delay prediction
df_eligible = df_clean.filter(
    F.col("quality_status") == "eligible"
)

eligible_count = df_eligible.count()

# Restrict the dataset to the planned three-month period
df_scope = df_eligible.filter(
    (F.col("flight_date") >= F.lit("2025-01-01").cast("date"))
    & (F.col("flight_date") < F.lit("2025-04-01").cast("date"))
)

scope_count = df_scope.count()

# Identify ambiguous flight keys
flight_key = [
    "flight_date",
    "airline",
    "flight_number",
    "origin_airport_id",
    "dest_airport_id",
    "scheduled_dep_time"
]

conflicting_keys = (
    df_scope.groupBy(*flight_key)
    .count()
    .filter(F.col("count") > 1)
    .select(*flight_key)
)

# Exclude all records associated with ambiguous keys
df = df_scope.join(
    conflicting_keys,
    on=flight_key,
    how="left_anti"
)

# COMMAND ----------

# Convert HHMM time to minutes since midnight
def hhmm_to_minutes(column_name):
    value = F.col(column_name)

    hours = F.floor(value / 100)
    minutes = F.pmod(value, F.lit(100))

    return F.pmod(
        hours * 60 + minutes,
        F.lit(1440)
    ).cast("int")


df = (
    df.withColumn(
        "dep_minute_of_day",
        hhmm_to_minutes("scheduled_dep_time")
    )
    .withColumn(
        "arr_minute_of_day",
        hhmm_to_minutes("scheduled_arr_time")
    )
    .withColumn(
        "scheduled_dep_hour",
        F.floor(F.col("dep_minute_of_day") / 60)
    )
    .withColumn(
        "scheduled_arr_hour",
        F.floor(F.col("arr_minute_of_day") / 60)
    )
)

# COMMAND ----------

# Convert time into cyclical numerical features
MINUTES_PER_DAY = 1440
TIME_FACTOR = 2 * math.pi / MINUTES_PER_DAY

df = (
    df.withColumn(
        "dep_time_sin",
        F.sin(F.col("dep_minute_of_day") * TIME_FACTOR)
    )
    .withColumn(
        "dep_time_cos",
        F.cos(F.col("dep_minute_of_day") * TIME_FACTOR)
    )
    .withColumn(
        "arr_time_sin",
        F.sin(F.col("arr_minute_of_day") * TIME_FACTOR)
    )
    .withColumn(
        "arr_time_cos",
        F.cos(F.col("arr_minute_of_day") * TIME_FACTOR)
    )
    .withColumn(
        "day_of_week",
        (F.weekday("flight_date") + 1).cast("string")
    )
)

# COMMAND ----------

# Assign chronological dataset splits
df = df.withColumn(
    "dataset_split",
    F.when(
        F.col("flight_date") < F.lit("2025-02-01").cast("date"),
        "train"
    ).when(
        F.col("flight_date") < F.lit("2025-03-01").cast("date"),
        "validation"
    ).otherwise("test")
)

# COMMAND ----------

# Explicitly define permitted model features
CATEGORICAL_FEATURES = [
    "airline",
    "origin",
    "destination",
    "day_of_week"
]

NUMERICAL_FEATURES = [
    "dep_time_sin",
    "dep_time_cos",
    "arr_time_sin",
    "arr_time_cos",
    "scheduled_duration",
    "distance_miles"
]

# Metadata retained for analysis and traceability
METADATA_COLUMNS = [
    "flight_date",
    "flight_number",
    "origin_airport_id",
    "dest_airport_id",
    "scheduled_dep_hour",
    "scheduled_arr_hour",
    "source_file",
    "dataset_split"
]

df_features = df.select(
    *METADATA_COLUMNS,
    *CATEGORICAL_FEATURES,
    *NUMERICAL_FEATURES,
    "label"
)

df_features.printSchema()
df_features.show(5, truncate=False)

# COMMAND ----------

# Persist the feature dataset
(
    df_features.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(FEATURES_TABLE)
)

# COMMAND ----------

# Validate dataset splits
df_saved = spark.table(FEATURES_TABLE)

split_summary = (
    df_saved.groupBy("dataset_split")
    .agg(
        F.count("*").alias("records"),
        F.min("flight_date").alias("start_date"),
        F.max("flight_date").alias("end_date")
    )
    .orderBy("start_date")
)

split_summary.show()

split_rows = split_summary.collect()

assert {row["dataset_split"] for row in split_rows} == {
    "train",
    "validation",
    "test"
}, "Expected all three chronological splits."

feature_count = sum(row["records"] for row in split_rows)

print("Eligible cleaned records:", eligible_count)
print("Records outside scope:", eligible_count - scope_count)
print("Ambiguous records excluded:", scope_count - feature_count)
print("Final feature records:", feature_count)

# COMMAND ----------

# Verify that model features and labels are not missing
invalid_row = F.col("label").isNull() | ~F.col("label").isin(0, 1)

for feature in CATEGORICAL_FEATURES + NUMERICAL_FEATURES:
    invalid_row = invalid_row | F.col(feature).isNull()

assert df_saved.filter(invalid_row).limit(1).count() == 0, (
    "Missing features or invalid labels detected."
)

# COMMAND ----------

# Spark SQL exploratory analysis on training data only
summary = spark.sql(f"""
    SELECT
        airline,
        COUNT(*) AS total_flights,
        SUM(label) AS delayed_flights,
        ROUND(AVG(label) * 100, 2) AS delay_rate_pct,
        ROUND(AVG(distance_miles), 2) AS avg_distance
    FROM {FEATURES_TABLE}
    WHERE dataset_split = 'train'
    GROUP BY airline
    ORDER BY total_flights DESC
""")

summary.show(truncate=False)

(
    summary.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(SUMMARY_TABLE)
)

print("Feature engineering complete.")