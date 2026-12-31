# Databricks notebook source

# Define V2.0 catalog, schema and volume configuration

CATALOG = "workspace"

SCHEMA = "flight_delay_prediction_v2"

RAW_VOLUME = "raw_files"

MODEL_VOLUME = "model_artifacts"

DATABASE = f"{CATALOG}.{SCHEMA}"

RAW_VOLUME_PATH = (
    f"/Volumes/{CATALOG}/{SCHEMA}/{RAW_VOLUME}"
)

MODEL_VOLUME_PATH = (
    f"/Volumes/{CATALOG}/{SCHEMA}/{MODEL_VOLUME}"
)

print(f"Database: {DATABASE}")
print(f"Raw volume: {RAW_VOLUME_PATH}")
print(f"Model volume: {MODEL_VOLUME_PATH}")


# COMMAND ----------

# Create the V2.0 schema

spark.sql(
    f"CREATE SCHEMA IF NOT EXISTS {DATABASE}"
)

print(f"Schema ready: {DATABASE}")


# COMMAND ----------

# Create the Unity Catalog volumes

spark.sql(
    f"CREATE VOLUME IF NOT EXISTS "
    f"{DATABASE}.{RAW_VOLUME}"
)

spark.sql(
    f"CREATE VOLUME IF NOT EXISTS "
    f"{DATABASE}.{MODEL_VOLUME}"
)

spark.sql(
    f"CREATE VOLUME IF NOT EXISTS "
    f"{DATABASE}.reference_files"
)

print("Volumes created successfully.")


# COMMAND ----------

# Verify the schema and volume configuration

spark.sql(
    f"SHOW VOLUMES IN {DATABASE}"
).show(truncate=False)

spark.sql(
    f"SHOW TABLES IN {DATABASE}"
).show(truncate=False)

print("V2.0 infrastructure setup complete.")