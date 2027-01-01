# Databricks notebook source

# Import libraries and define benchmark configuration

import time
import statistics

from pyspark.sql import functions as F


DATABASE = "workspace.flight_delay_prediction_v2"

SILVER_TABLE = f"{DATABASE}.silver_flights"

AIRPORTS_TABLE = f"{DATABASE}.silver_airports"

NUM_TRIALS = 4

START_DATE = "2025-01-01"

END_DATE = "2026-01-01"


# COMMAND ----------

# Load the flight and airport benchmark datasets

flights_df = (

    spark.table(SILVER_TABLE)

    .filter(
        F.col("quality_status") == "eligible"
    )

    .filter(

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

    .select(

        F.upper(
            F.trim(F.col("origin"))
        ).alias("airport_code")

    )

)

airports_df = (

    spark.table(AIRPORTS_TABLE)

    .select(
        "airport_code",
        "region_code",
        "ourairports_id"
    )

)

flight_count = flights_df.count()

airport_count = airports_df.count()

print(f"Flight benchmark records: {flight_count:,}")

print(f"Airport reference records: {airport_count:,}")


# COMMAND ----------

# Verify uniqueness of airport reference join keys

duplicate_codes_df = (

    airports_df

    .groupBy("airport_code")

    .count()

    .filter(
        F.col("count") > 1
    )

)

if duplicate_codes_df.limit(1).count() > 0:

    raise RuntimeError(
        "Duplicate airport lookup keys detected."
    )

print("Airport reference keys verified.")


# COMMAND ----------

# Define a function for constructing comparable benchmark queries

def build_benchmark_query(strategy):

    if strategy == "sort_merge":

        joined_df = (

            flights_df.hint("merge")

            .join(

                airports_df.hint("merge"),

                on="airport_code",

                how="left"

            )

        )

    elif strategy == "broadcast":

        joined_df = (

            flights_df

            .join(

                F.broadcast(airports_df),

                on="airport_code",

                how="left"

            )

        )

    elif strategy == "automatic":

        joined_df = (

            flights_df

            .join(

                airports_df,

                on="airport_code",

                how="left"

            )

        )

    else:

        raise ValueError(
            f"Unknown benchmark strategy: {strategy}"
        )

    result_df = (

        joined_df

        .withColumn(
            "airport_matched",
            F.col("ourairports_id").isNotNull()
        )

        .groupBy(
            "region_code",
            "airport_matched"
        )

        .agg(
            F.count("*").alias("flight_count")
        )

    )

    return result_df


# COMMAND ----------

# Inspect the planned join execution strategies

for strategy in [
    "automatic",
    "sort_merge",
    "broadcast"
]:

    print("\n" + "=" * 60)

    print(f"EXECUTION PLAN: {strategy.upper()}")

    print("=" * 60)

    build_benchmark_query(
        strategy
    ).explain(mode="formatted")


# COMMAND ----------

# Define the result verification function

def result_signature(rows):

    return {

        (
            row["region_code"],
            row["airport_matched"]
        ): row["flight_count"]

        for row in rows

    }


# COMMAND ----------

# Define the timed benchmark execution function

def run_benchmark(strategy):

    query_df = build_benchmark_query(
        strategy
    )

    start_time = time.perf_counter()

    rows = query_df.collect()

    elapsed_time = (
        time.perf_counter() - start_time
    )

    result_count = sum(
        row["flight_count"]
        for row in rows
    )

    if result_count != flight_count:

        raise RuntimeError(
            f"Row count mismatch for {strategy}. "
            f"Expected {flight_count:,}, "
            f"found {result_count:,}."
        )

    return (
        elapsed_time,
        result_signature(rows)
    )


# COMMAND ----------

# Warm up both benchmark queries and verify equivalent results

print("Running warm-up queries...")

merge_warmup_time, merge_signature = (
    run_benchmark("sort_merge")
)

broadcast_warmup_time, broadcast_signature = (
    run_benchmark("broadcast")
)

if merge_signature != broadcast_signature:

    raise RuntimeError(
        "Join strategies produced different results."
    )

print("Warm-up completed successfully.")

print("Both join strategies produced identical results.")


# COMMAND ----------

# Execute repeated benchmark trials

benchmark_results = {

    "sort_merge": [],

    "broadcast": []

}

for trial in range(1, NUM_TRIALS + 1):

    print(f"\nTrial {trial}")

    if trial % 2 == 1:

        strategy_order = [
            "sort_merge",
            "broadcast"
        ]

    else:

        strategy_order = [
            "broadcast",
            "sort_merge"
        ]

    for strategy in strategy_order:

        elapsed_time, signature = (
            run_benchmark(strategy)
        )

        if signature != merge_signature:

            raise RuntimeError(
                f"Unexpected benchmark result "
                f"for {strategy}."
            )

        benchmark_results[strategy].append(
            elapsed_time
        )

        print(
            f"{strategy}: "
            f"{elapsed_time:.3f} seconds"
        )


# COMMAND ----------

# Calculate benchmark performance statistics

merge_times = benchmark_results[
    "sort_merge"
]

broadcast_times = benchmark_results[
    "broadcast"
]

merge_median = statistics.median(
    merge_times
)

broadcast_median = statistics.median(
    broadcast_times
)

speed_ratio = (
    merge_median / broadcast_median
)

runtime_reduction_pct = (

    (
        merge_median - broadcast_median
    )

    / merge_median

    * 100

)


# COMMAND ----------

# Display the final Spark performance benchmark summary

print("=" * 64)

print("SPARK JOIN PERFORMANCE BENCHMARK")

print("=" * 64)

print(f"Eligible flight records: {flight_count:,}")

print(f"Airport lookup records: {airport_count:,}")

print(f"Measured trials per strategy: {NUM_TRIALS}")

print("Warm-up executions excluded from measured results.")

print("\nExecution times (seconds):")

print(
    f"{'Trial':<10}"
    f"{'Sort-merge hint':>20}"
    f"{'Broadcast hint':>20}"
)

for index in range(NUM_TRIALS):

    print(
        f"{index + 1:<10}"
        f"{merge_times[index]:>20.3f}"
        f"{broadcast_times[index]:>20.3f}"
    )

print(
    f"{'Minimum':<10}"
    f"{min(merge_times):>20.3f}"
    f"{min(broadcast_times):>20.3f}"
)

print(
    f"{'Median':<10}"
    f"{merge_median:>20.3f}"
    f"{broadcast_median:>20.3f}"
)

print(
    f"{'Maximum':<10}"
    f"{max(merge_times):>20.3f}"
    f"{max(broadcast_times):>20.3f}"
)

print(
    f"\nSort-merge / broadcast runtime ratio: "
    f"{speed_ratio:.2f}x"
)

print(
    f"Broadcast median runtime reduction: "
    f"{runtime_reduction_pct:.2f}%"
)

print("\nAll benchmark outputs reconciled successfully.")

print("Spark performance benchmark complete.")

print("=" * 64)