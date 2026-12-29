# Databricks notebook source
from pyspark.sql import functions as F

CATALOG = "workspace"
SCHEMA = "flight_delay_prediction"
VOLUME = "raw_files"

VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"

RAW_TABLE = f"{CATALOG}.{SCHEMA}.flights_raw"

YEARS_MONTHS = [(2025, 1), (2025, 2), (2025, 3)]

FILE_PATHS = [
    f"{VOLUME_PATH}/flights_{year}_{month:02d}.csv"
    for year, month in YEARS_MONTHS
]

# COMMAND ----------

# Verify uploaded files
for file in dbutils.fs.ls(VOLUME_PATH):
    print(file.name, file.size)

# COMMAND ----------

# Read CSV data into a Spark DataFrame
df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "false")
    .option("mode", "FAILFAST")
    .option("enforceSchema", "false")
    .csv(FILE_PATHS)
)

print("Number of columns:", len(df.columns))
df.printSchema()

# COMMAND ----------

# Select the columns relevant to our project
required_columns = [
    "Year",
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "FlightDate",
    "Reporting_Airline",
    "Flight_Number_Reporting_Airline",
    "OriginAirportID",
    "DestAirportID",
    "Origin",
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

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df_raw = df.select(
    *required_columns,
    F.col("_metadata.file_name").alias("source_file"),
    F.current_timestamp().alias("ingested_at")
)

df_raw.show(5)

# COMMAND ----------

# Save the ingested records as a Delta Lake table
(
    df_raw.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(RAW_TABLE)
)

# COMMAND ----------

# Verify ingestion results
df_saved = spark.table(RAW_TABLE)

summary = (
    df_saved.groupBy("source_file")
    .count()
    .orderBy("source_file")
)

summary.show()

print("Total records:", df_saved.count())
print("Ingestion complete.")