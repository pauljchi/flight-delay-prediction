# Databricks notebook source

# Import libraries and define configuration

import math

from pyspark.sql import functions as F


CATALOG = "workspace"

SCHEMA = "flight_delay_prediction_v2"

DATABASE = f"{CATALOG}.{SCHEMA}"

SILVER_TABLE = f"{DATABASE}.silver_flights"

AIRPORTS_TABLE = f"{DATABASE}.silver_airports"

SILVER_TRACKING_TABLE = (
    f"{DATABASE}.silver_processed_files"
)

FEATURES_TABLE = f"{DATABASE}.gold_flight_features"

SUMMARY_TABLE = f"{DATABASE}.gold_flight_summary"


START_DATE = "2025-01-01"

VALIDATION_START_DATE = "2025-09-01"

TEST_START_DATE = "2025-11-01"

END_DATE = "2026-01-01"


# COMMAND ----------

# Define the machine learning feature contract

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

METADATA_COLUMNS = [
    "flight_date",
    "flight_number",
    "origin_airport_id",
    "dest_airport_id",
    "scheduled_dep_hour",
    "scheduled_arr_hour",
    "source_file",
    "record_hash",
    "dataset_split"
]

AIRPORT_ATTRIBUTES = [
    ("ourairports_id", "ourairports_id"),
    ("airport_name", "airport_name"),
    ("icao_code", "icao_code"),
    ("latitude", "latitude"),
    ("longitude", "longitude"),
    ("elevation_ft", "elevation_ft"),
    ("region_code", "region"),
    ("municipality", "municipality")
]

AIRPORT_METADATA_COLUMNS = [
    f"{prefix}_{suffix}"

    for prefix in ["origin", "destination"]

    for source_column, suffix in AIRPORT_ATTRIBUTES
]


# COMMAND ----------

# Verify that all twelve monthly Silver files are available

expected_files = {
    f"flights_2025_{month:02d}.csv"
    for month in range(1, 13)
}

processed_files = {

    row["source_file"]

    for row in (
        spark.table(SILVER_TRACKING_TABLE)
        .select("source_file")
        .distinct()
        .collect()
    )
}

missing_files = expected_files - processed_files

if missing_files:

    raise RuntimeError(
        f"Missing required Silver files: "
        f"{sorted(missing_files)}"
    )

print("All twelve monthly Silver files are available.")


# COMMAND ----------

# Select eligible Silver flights within the modeling period

eligible_df = (
    spark.table(SILVER_TABLE)
    .filter(
        F.col("quality_status") == "eligible"
    )
)

in_scope_condition = (

    (
        F.col("flight_date")
        >= F.lit(START_DATE).cast("date")
    )

    &

    (
        F.col("flight_date")
        < F.lit(END_DATE).cast("date")
    )

)

scope_summary = eligible_df.agg(

    F.count("*").alias("eligible_count"),

    F.count(
        F.when(
            in_scope_condition,
            1
        )
    ).alias("in_scope_count")

).first()

eligible_count = scope_summary["eligible_count"]

in_scope_count = scope_summary["in_scope_count"]

outside_scope_count = (
    eligible_count - in_scope_count
)

in_scope_df = eligible_df.filter(
    in_scope_condition
)

print(f"Eligible Silver records: {eligible_count:,}")

print(f"Records within scope: {in_scope_count:,}")

print(f"Records outside scope: {outside_scope_count:,}")


# COMMAND ----------

# Identify ambiguous flight identities

FLIGHT_KEY = [
    "flight_date",
    "airline",
    "flight_number",
    "origin_airport_id",
    "dest_airport_id",
    "scheduled_dep_time"
]

ambiguous_keys_df = (

    in_scope_df

    .groupBy(*FLIGHT_KEY)

    .agg(
        F.count("*").alias("records_for_key")
    )

    .filter(
        F.col("records_for_key") > 1
    )

)

ambiguity_summary = ambiguous_keys_df.agg(

    F.count("*").alias("ambiguous_keys"),

    F.coalesce(
        F.sum("records_for_key"),
        F.lit(0)
    ).alias("ambiguous_records")

).first()

ambiguous_key_count = (
    ambiguity_summary["ambiguous_keys"]
)

ambiguous_record_count = (
    ambiguity_summary["ambiguous_records"]
)

print(
    f"Ambiguous flight keys: "
    f"{ambiguous_key_count:,}"
)

print(
    f"Ambiguous records excluded: "
    f"{ambiguous_record_count:,}"
)


# COMMAND ----------

# Remove all records associated with ambiguous flight keys

unique_flights_df = (

    in_scope_df

    .join(
        ambiguous_keys_df.select(*FLIGHT_KEY),
        on=FLIGHT_KEY,
        how="left_anti"
    )

)

expected_gold_count = (
    in_scope_count - ambiguous_record_count
)

if expected_gold_count == 0:

    raise RuntimeError(
        "No eligible unambiguous flights remain."
    )

print(
    f"Expected Gold feature records: "
    f"{expected_gold_count:,}"
)


# COMMAND ----------

# Load and validate the airport reference dimension

airports_df = spark.table(AIRPORTS_TABLE)

duplicate_airport_codes_df = (

    airports_df

    .groupBy("airport_code")

    .count()

    .filter(
        F.col("count") > 1
    )

)

if duplicate_airport_codes_df.limit(1).count() > 0:

    duplicate_airport_codes_df.show(truncate=False)

    raise RuntimeError(
        "Airport reference join keys are not unique."
    )


# COMMAND ----------

# Create separate origin and destination airport lookups

def create_airport_lookup(prefix, join_column):

    return airports_df.select(

        F.col("airport_code").alias(join_column),

        *[
            F.col(source_column).alias(
                f"{prefix}_{suffix}"
            )

            for source_column, suffix
            in AIRPORT_ATTRIBUTES
        ]
    )


origin_lookup_df = create_airport_lookup(
    "origin",
    "origin"
)

destination_lookup_df = create_airport_lookup(
    "destination",
    "destination"
)


# COMMAND ----------

# Enrich eligible flights with airport reference information

enriched_df = (

    unique_flights_df

    .withColumn(
        "origin",
        F.upper(F.trim(F.col("origin")))
    )

    .withColumn(
        "destination",
        F.upper(F.trim(F.col("destination")))
    )

    .join(
        F.broadcast(origin_lookup_df),
        on="origin",
        how="left"
    )

    .join(
        F.broadcast(destination_lookup_df),
        on="destination",
        how="left"
    )

)


# COMMAND ----------

# Define the HHMM to minutes conversion function

def hhmm_to_minutes(column_name):

    column = F.col(column_name)

    hours = F.floor(column / 100)

    minutes = F.pmod(
        column,
        F.lit(100)
    )

    total_minutes = (
        hours * 60 + minutes
    )

    return F.pmod(
        total_minutes,
        F.lit(1440)
    ).cast("int")


# COMMAND ----------

# Engineer scheduled departure and arrival time features

CYCLE_FACTOR = (
    2 * math.pi / 1440
)

featured_df = (

    enriched_df

    .withColumn(
        "dep_minutes",
        hhmm_to_minutes("scheduled_dep_time")
    )

    .withColumn(
        "arr_minutes",
        hhmm_to_minutes("scheduled_arr_time")
    )

    .withColumn(
        "scheduled_dep_hour",
        F.floor(
            F.col("dep_minutes") / 60
        ).cast("int")
    )

    .withColumn(
        "scheduled_arr_hour",
        F.floor(
            F.col("arr_minutes") / 60
        ).cast("int")
    )

    .withColumn(
        "dep_time_sin",
        F.sin(
            F.col("dep_minutes") * CYCLE_FACTOR
        )
    )

    .withColumn(
        "dep_time_cos",
        F.cos(
            F.col("dep_minutes") * CYCLE_FACTOR
        )
    )

    .withColumn(
        "arr_time_sin",
        F.sin(
            F.col("arr_minutes") * CYCLE_FACTOR
        )
    )

    .withColumn(
        "arr_time_cos",
        F.cos(
            F.col("arr_minutes") * CYCLE_FACTOR
        )
    )

    .withColumn(
        "day_of_week",
        (
            F.weekday("flight_date") + 1
        ).cast("string")
    )

)


# COMMAND ----------

# Assign chronological machine learning dataset splits

split_df = featured_df.withColumn(

    "dataset_split",

    F.when(
        F.col("flight_date")
        < F.lit(VALIDATION_START_DATE).cast("date"),
        "train"
    )

    .when(
        F.col("flight_date")
        < F.lit(TEST_START_DATE).cast("date"),
        "validation"
    )

    .otherwise("test")

)


# COMMAND ----------

# Select the final Gold feature columns

gold_features_df = split_df.select(

    *METADATA_COLUMNS,

    *CATEGORICAL_FEATURES,

    *NUMERICAL_FEATURES,

    *AIRPORT_METADATA_COLUMNS,

    "label"

)


# COMMAND ----------

# Persist the Gold feature table

(

    gold_features_df.write

    .format("delta")

    .mode("overwrite")

    .saveAsTable(FEATURES_TABLE)

)

gold_features_df = spark.table(FEATURES_TABLE)

print(f"Gold feature table saved: {FEATURES_TABLE}")


# COMMAND ----------

# Define checks for invalid machine learning inputs

invalid_feature_condition = (

    F.col("label").isNull()

    |

    (~F.col("label").isin(0, 1))

)

for column in CATEGORICAL_FEATURES:

    invalid_feature_condition = (

        invalid_feature_condition

        |

        F.col(column).isNull()

        |

        (F.length(F.col(column)) == 0)

    )

for column in NUMERICAL_FEATURES:

    invalid_feature_condition = (

        invalid_feature_condition

        |

        F.col(column).isNull()

        |

        F.isnan(F.col(column))

        |

        (
            F.abs(F.col(column))
            == F.lit(float("inf"))
        )

    )


# COMMAND ----------

# Validate Gold features and summarize dataset splits

split_summary_df = (

    gold_features_df

    .groupBy("dataset_split")

    .agg(

        F.count("*").alias("records"),

        F.min("flight_date").alias("start_date"),

        F.max("flight_date").alias("end_date"),

        F.count(
            F.when(
                invalid_feature_condition,
                1
            )
        ).alias("invalid_feature_rows"),

        F.count(
            F.when(

                F.col(
                    "origin_ourairports_id"
                ).isNotNull()

                &

                F.col(
                    "destination_ourairports_id"
                ).isNotNull(),

                1
            )
        ).alias("both_airports_matched")

    )

)

split_results = split_summary_df.collect()

split_map = {
    row["dataset_split"]: row
    for row in split_results
}

if set(split_map) != {
    "train",
    "validation",
    "test"
}:

    raise RuntimeError(
        "One or more required dataset splits are missing."
    )

total_gold_records = sum(
    row["records"]
    for row in split_results
)

total_invalid_rows = sum(
    row["invalid_feature_rows"]
    for row in split_results
)

total_matched_flights = sum(
    row["both_airports_matched"]
    for row in split_results
)

if total_gold_records != expected_gold_count:

    raise RuntimeError(
        f"Gold row count mismatch. "
        f"Expected {expected_gold_count:,}, "
        f"found {total_gold_records:,}."
    )

if total_invalid_rows > 0:

    raise RuntimeError(
        f"Invalid ML feature rows: "
        f"{total_invalid_rows:,}"
    )

airport_coverage = (
    total_matched_flights
    / total_gold_records
)


# COMMAND ----------

# Create the training-period airline summary

training_df = gold_features_df.filter(
    F.col("dataset_split") == "train"
)

flight_summary_df = (

    training_df

    .groupBy("airline")

    .agg(

        F.count("*").alias("total_flights"),

        F.sum("label").alias("delayed_flights"),

        F.round(
            F.avg("distance_miles"),
            2
        ).alias("avg_distance")

    )

    .withColumn(
        "delay_rate_pct",
        F.round(
            F.col("delayed_flights")
            / F.col("total_flights") * 100,
            2
        )
    )

    .select(
        "airline",
        "total_flights",
        "delayed_flights",
        "delay_rate_pct",
        "avg_distance"
    )

)

(

    flight_summary_df.write

    .format("delta")

    .mode("overwrite")

    .saveAsTable(SUMMARY_TABLE)

)

spark.table(SUMMARY_TABLE).orderBy(
    F.desc("total_flights")
).show(truncate=False)

print("Gold airline summary saved.")


# COMMAND ----------

# Display the final Gold execution summary

print("=" * 64)

print("GOLD FEATURE ENGINEERING SUMMARY")

print("=" * 64)

print(f"Eligible Silver records: {eligible_count:,}")

print(f"Records outside scope: {outside_scope_count:,}")

print(f"Ambiguous records excluded: {ambiguous_record_count:,}")

print(f"Final Gold records: {total_gold_records:,}")

print(f"Invalid ML feature rows: {total_invalid_rows:,}")

print(f"Complete airport coverage: {airport_coverage:.2%}")

print("\nDataset splits:")

print(
    f"{'Split':<12}"
    f"{'Records':>12}"
    f"{'Start date':>14}"
    f"{'End date':>14}"
)

for split in ["train", "validation", "test"]:

    row = split_map[split]

    print(
        f"{split:<12}"
        f"{row['records']:>12,}"
        f"{str(row['start_date']):>14}"
        f"{str(row['end_date']):>14}"
    )

print("\nGold row count reconciliation successful.")

print("Feature engineering complete.")

print("=" * 64)