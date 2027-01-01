# Databricks notebook source

# Import libraries and define configuration

from pyspark.sql import functions as F


CATALOG = "workspace"

SCHEMA = "flight_delay_prediction_v2"

DATABASE = f"{CATALOG}.{SCHEMA}"

AIRPORTS_PATH = (
    f"/Volumes/{CATALOG}/{SCHEMA}/"
    "reference_files/airports.csv"
)

AIRPORTS_TABLE = f"{DATABASE}.silver_airports"

SILVER_TABLE = f"{DATABASE}.silver_flights"

COUNTRY_CODES = [
    "US",
    "PR",
    "VI",
    "GU",
    "AS",
    "MP",
    "UM"
]

REQUIRED_COLUMNS = [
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
]


# COMMAND ----------

# Read and validate the raw airport reference dataset

raw_airports_df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "false")
    .option("multiLine", "true")
    .option("escape", '"')
    .option("mode", "FAILFAST")
    .csv(AIRPORTS_PATH)
)

missing_columns = [
    column
    for column in REQUIRED_COLUMNS
    if column not in raw_airports_df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing required airport columns: "
        f"{missing_columns}"
    )

raw_airport_count = raw_airports_df.count()

print(
    f"Raw airport reference records: "
    f"{raw_airport_count:,}"
)


# COMMAND ----------

# Normalize airport reference columns

normalized_airports_df = raw_airports_df.select(

    F.expr(
        "try_cast(id AS BIGINT)"
    ).alias("ourairports_id"),

    F.trim(
        F.col("ident")
    ).alias("airport_ident"),

    F.upper(
        F.trim(F.col("iata_code"))
    ).alias("airport_code"),

    F.upper(
        F.trim(F.col("icao_code"))
    ).alias("icao_code"),

    F.trim(
        F.col("name")
    ).alias("airport_name"),

    F.trim(
        F.col("type")
    ).alias("airport_type"),

    F.expr(
        "try_cast(latitude_deg AS DOUBLE)"
    ).alias("latitude"),

    F.expr(
        "try_cast(longitude_deg AS DOUBLE)"
    ).alias("longitude"),

    F.expr(
        "try_cast(elevation_ft AS DOUBLE)"
    ).alias("elevation_ft"),

    F.upper(
        F.trim(F.col("iso_country"))
    ).alias("country_code"),

    F.trim(
        F.col("iso_region")
    ).alias("region_code"),

    F.trim(
        F.col("municipality")
    ).alias("municipality")

)


# COMMAND ----------

# Filter airports to the relevant geographical scope

candidate_airports_df = (
    normalized_airports_df
    .filter(
        F.col("country_code").isin(COUNTRY_CODES)
    )
    .filter(
        F.col("airport_code").rlike(
            "^[A-Z]{3}$"
        )
    )
    .filter(
        F.col("ourairports_id") > 0
    )
    .filter(
        F.col("latitude").between(-90, 90)
        &
        F.col("longitude").between(-180, 180)
    )
    .dropDuplicates()
)

candidate_count = candidate_airports_df.count()

print(
    f"Candidate airport reference records: "
    f"{candidate_count:,}"
)


# COMMAND ----------

# Identify ambiguous airport codes

ambiguous_codes_df = (
    candidate_airports_df
    .groupBy("airport_code")
    .count()
    .filter(
        F.col("count") > 1
    )
)

ambiguous_code_count = ambiguous_codes_df.count()

print(
    f"Ambiguous airport codes: "
    f"{ambiguous_code_count:,}"
)

if ambiguous_code_count > 0:

    ambiguous_codes_df.show(truncate=False)


# COMMAND ----------

# Exclude ambiguous codes and create the airport dimension

airports_df = (
    candidate_airports_df
    .join(
        ambiguous_codes_df.select("airport_code"),
        on="airport_code",
        how="left_anti"
    )
    .withColumn(
        "reference_source_file",
        F.lit("airports.csv")
    )
    .withColumn(
        "reference_loaded_at",
        F.current_timestamp()
    )
)

airport_count = airports_df.count()

if airport_count == 0:

    raise RuntimeError(
        "No valid airport reference records remain."
    )

duplicate_codes_df = (
    airports_df
    .groupBy("airport_code")
    .count()
    .filter(
        F.col("count") > 1
    )
)

if duplicate_codes_df.count() > 0:

    raise RuntimeError(
        "Airport dimension contains duplicate keys."
    )

print(
    f"Final unique airport reference records: "
    f"{airport_count:,}"
)


# COMMAND ----------

# Persist the airport reference table

(
    airports_df.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(AIRPORTS_TABLE)
)

airports_df = spark.table(AIRPORTS_TABLE)

print(f"Airport reference table saved: {AIRPORTS_TABLE}")

airports_df.select(
    "airport_code",
    "icao_code",
    "airport_name",
    "latitude",
    "longitude",
    "region_code"
).show(
    10,
    truncate=False
)


# COMMAND ----------

# Identify airport codes used by eligible flights

eligible_flights_df = (
    spark.table(SILVER_TABLE)
    .filter(
        F.col("quality_status") == "eligible"
    )
    .withColumn(
        "origin",
        F.upper(F.trim(F.col("origin")))
    )
    .withColumn(
        "destination",
        F.upper(F.trim(F.col("destination")))
    )
)

airport_usage_df = (
    eligible_flights_df
    .select(
        F.explode(
            F.array(
                F.col("origin"),
                F.col("destination")
            )
        ).alias("airport_code")
    )
    .groupBy("airport_code")
    .agg(
        F.count("*").alias("flight_endpoint_count")
    )
)

print("Airport codes used by eligible flights:")

airport_usage_df.orderBy(
    F.desc("flight_endpoint_count")
).show(
    10,
    truncate=False
)


# COMMAND ----------

# Measure airport reference coverage

missing_airports_df = (
    airport_usage_df
    .join(
        airports_df.select("airport_code"),
        on="airport_code",
        how="left_anti"
    )
)

used_airport_count = airport_usage_df.count()

missing_airport_count = missing_airports_df.count()

matched_airport_count = (
    used_airport_count - missing_airport_count
)

airport_coverage = (
    matched_airport_count / used_airport_count
    if used_airport_count > 0
    else 0
)

print(
    f"Unique airports used by eligible flights: "
    f"{used_airport_count:,}"
)

print(
    f"Matched airport codes: "
    f"{matched_airport_count:,}"
)

print(
    f"Unmatched airport codes: "
    f"{missing_airport_count:,}"
)

print(
    f"Airport reference coverage: "
    f"{airport_coverage:.2%}"
)

print("\nUnmatched airport codes:")

missing_airports_df.orderBy(
    F.desc("flight_endpoint_count")
).show(truncate=False)


# COMMAND ----------

# Prepare separate origin and destination lookup DataFrames

def create_airport_lookup(prefix, join_column):

    return airports_df.select(

        F.col("airport_code").alias(join_column),

        F.col("ourairports_id").alias(
            f"{prefix}_ourairports_id"
        ),

        F.col("airport_name").alias(
            f"{prefix}_airport_name"
        ),

        F.col("icao_code").alias(
            f"{prefix}_icao_code"
        ),

        F.col("latitude").alias(
            f"{prefix}_latitude"
        ),

        F.col("longitude").alias(
            f"{prefix}_longitude"
        ),

        F.col("elevation_ft").alias(
            f"{prefix}_elevation_ft"
        ),

        F.col("region_code").alias(
            f"{prefix}_region"
        ),

        F.col("municipality").alias(
            f"{prefix}_municipality"
        )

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

# Test flight enrichment using broadcast joins

enriched_flights_df = (
    eligible_flights_df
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

print("Sample enriched flight records:")

enriched_flights_df.select(
    "flight_date",
    "origin",
    "origin_airport_name",
    "destination",
    "destination_airport_name",
    "origin_latitude",
    "origin_longitude",
    "destination_latitude",
    "destination_longitude"
).show(
    5,
    truncate=False
)


# COMMAND ----------

# Verify join cardinality and flight-level coverage

original_flight_count = eligible_flights_df.count()

coverage_summary = enriched_flights_df.agg(

    F.count("*").alias("enriched_flights"),

    F.count(
        "origin_ourairports_id"
    ).alias("origin_matched"),

    F.count(
        "destination_ourairports_id"
    ).alias("destination_matched"),

    F.count(
        F.when(
            F.col("origin_ourairports_id").isNotNull()
            &
            F.col(
                "destination_ourairports_id"
            ).isNotNull(),
            F.lit(1)
        )
    ).alias("both_matched")

).first()

enriched_flight_count = (
    coverage_summary["enriched_flights"]
)

if original_flight_count != enriched_flight_count:

    raise RuntimeError(
        "Airport reference joins changed the "
        "number of eligible flight records."
    )

print(
    f"Original eligible flight records: "
    f"{original_flight_count:,}"
)

print(
    f"Enriched flight records: "
    f"{enriched_flight_count:,}"
)

print(
    f"Flights with matched origin: "
    f"{coverage_summary['origin_matched']:,}"
)

print(
    f"Flights with matched destination: "
    f"{coverage_summary['destination_matched']:,}"
)

print(
    f"Flights with both airports matched: "
    f"{coverage_summary['both_matched']:,}"
)

if enriched_flight_count > 0:

    both_matched_rate = (
        coverage_summary["both_matched"]
        / enriched_flight_count
    )

    print(
        f"Complete flight-level airport coverage: "
        f"{both_matched_rate:.2%}"
    )

print("Airport join cardinality verified.")

print("Airport reference integration complete.")