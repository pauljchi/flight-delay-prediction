# Databricks notebook source
# Import libraries and configure evaluation

import mlflow
import mlflow.spark

from pyspark.sql import functions as F
from pyspark.ml.functions import vector_to_array
from pyspark.ml.evaluation import BinaryClassificationEvaluator

CATALOG = "workspace"
SCHEMA = "flight_delay_prediction"

FEATURES_TABLE = f"{CATALOG}.{SCHEMA}.flight_features"

MODEL_SELECTION_TABLE = f"{CATALOG}.{SCHEMA}.model_selection"

PREDICTIONS_TABLE = f"{CATALOG}.{SCHEMA}.flight_predictions"

EVALUATION_TABLE = f"{CATALOG}.{SCHEMA}.model_evaluation"

MODEL_VOLUME_PATH = (
    f"/Volumes/{CATALOG}/{SCHEMA}/model_artifacts"
)

EXPERIMENT_NAME = "/Shared/flight-delay-prediction-experiments"

mlflow.set_experiment(EXPERIMENT_NAME)

# COMMAND ----------

# Load the saved model and metadata

metadata_rows = spark.table(
    MODEL_SELECTION_TABLE
).limit(2).collect()

if len(metadata_rows) != 1:
    raise RuntimeError(
        "Expected exactly one selected model."
    )

metadata = metadata_rows[0]

model_name = metadata["model_name"]
model_uri = metadata["model_uri"]
training_run_id = metadata["mlflow_run_id"]
decision_threshold = metadata["decision_threshold"]

model = mlflow.spark.load_model(
    model_uri,
    dfs_tmpdir=MODEL_VOLUME_PATH
)

print(f"Loaded model: {model_name}")
print(f"Model URI: {model_uri}")
print(f"Decision threshold: {decision_threshold}")

# COMMAND ----------

# Load the held-out test dataset

test_df = spark.table(FEATURES_TABLE).filter(
    F.col("dataset_split") == "test"
)

test_summary = test_df.agg(
    F.count("*").alias("records"),
    F.min("flight_date").alias("start_date"),
    F.max("flight_date").alias("end_date")
).first()

test_count = test_summary["records"]

if test_count == 0:
    raise RuntimeError("Test dataset is empty.")

print(f"Test records: {test_count:,}")
print(f"Start date: {test_summary['start_date']}")
print(f"End date: {test_summary['end_date']}")

# COMMAND ----------

# Generate and save test predictions

scored_df = model.transform(test_df)

predictions_df = (
    scored_df
    .withColumn(
        "delay_probability",
        vector_to_array("probability")[1]
    )
    .withColumn(
        "predicted_delay",
        F.when(
            F.col("delay_probability") >= decision_threshold,
            1
        ).otherwise(0)
    )
    .select(
        "flight_date",
        "flight_number",
        "airline",
        "origin",
        "destination",
        "source_file",
        "label",
        "delay_probability",
        "predicted_delay"
    )
    .withColumn(
        "model_name",
        F.lit(model_name)
    )
    .withColumn(
        "decision_threshold",
        F.lit(decision_threshold)
    )
    .withColumn(
        "training_run_id",
        F.lit(training_run_id)
    )
)

predictions_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(PREDICTIONS_TABLE)

print("Test predictions saved successfully.")

predictions_df = spark.table(PREDICTIONS_TABLE)

predictions_df.select(
    "flight_date",
    "airline",
    "origin",
    "destination",
    "label",
    "delay_probability",
    "predicted_delay"
).show(10, truncate=False)

# COMMAND ----------

# Calculate the test confusion matrix

counts = predictions_df.agg(

    F.count("*").alias("records"),

    F.sum(F.when(
        (F.col("label") == 1) &
        (F.col("predicted_delay") == 1), 1
    ).otherwise(0)).alias("tp"),

    F.sum(F.when(
        (F.col("label") == 0) &
        (F.col("predicted_delay") == 0), 1
    ).otherwise(0)).alias("tn"),

    F.sum(F.when(
        (F.col("label") == 0) &
        (F.col("predicted_delay") == 1), 1
    ).otherwise(0)).alias("fp"),

    F.sum(F.when(
        (F.col("label") == 1) &
        (F.col("predicted_delay") == 0), 1
    ).otherwise(0)).alias("fn")

).first()

tp = counts["tp"]
tn = counts["tn"]
fp = counts["fp"]
fn = counts["fn"]

if counts["records"] != test_count:
    raise RuntimeError("Prediction record count mismatch.")

if tp + tn + fp + fn != test_count:
    raise RuntimeError("Confusion matrix count mismatch.")

print(f"True positives:  {tp:,}")
print(f"True negatives:  {tn:,}")
print(f"False positives: {fp:,}")
print(f"False negatives: {fn:,}")

# COMMAND ----------

# Calculate final test evaluation metrics

accuracy = (tp + tn) / test_count

precision = tp / (tp + fp) if tp + fp else 0.0

recall = tp / (tp + fn) if tp + fn else 0.0

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0.0
)

positive_rate = (tp + fn) / test_count

baseline_accuracy = 1 - positive_rate

roc_evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="delay_probability",
    metricName="areaUnderROC"
)

pr_evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="delay_probability",
    metricName="areaUnderPR"
)

roc_auc = roc_evaluator.evaluate(predictions_df)
pr_auc = pr_evaluator.evaluate(predictions_df)

test_metrics = {
    "test_accuracy": accuracy,
    "test_precision": precision,
    "test_recall": recall,
    "test_f1": f1,
    "test_roc_auc": roc_auc,
    "test_pr_auc": pr_auc,
    "test_positive_rate": positive_rate,
    "test_baseline_accuracy": baseline_accuracy
}

print("Final test evaluation results:\n")

for metric, value in test_metrics.items():
    print(f"{metric}: {value:.4f}")

# COMMAND ----------

# Log final evaluation metrics to MLflow

with mlflow.start_run(run_name="final_test_evaluation") as run:

    mlflow.log_params({
        "model_name": model_name,
        "training_run_id": training_run_id,
        "decision_threshold": decision_threshold,
        "test_records": test_count
    })

    mlflow.log_metrics(test_metrics)

    mlflow.log_metrics({
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn
    })

    evaluation_run_id = run.info.run_id

print(f"Evaluation run ID: {evaluation_run_id}")
print("Final test metrics logged to MLflow.")

# COMMAND ----------

# Save final evaluation results to Delta Lake

evaluation_record = {
    "model_name": model_name,
    "model_uri": model_uri,
    "training_run_id": training_run_id,
    "evaluation_run_id": evaluation_run_id,
    "decision_threshold": decision_threshold,
    "test_records": test_count,
    "test_start_date": test_summary["start_date"],
    "test_end_date": test_summary["end_date"],
    "true_positives": tp,
    "true_negatives": tn,
    "false_positives": fp,
    "false_negatives": fn,
    **test_metrics
}

evaluation_df = spark.createDataFrame(
    [evaluation_record]
).withColumn(
    "evaluated_at",
    F.current_timestamp()
)

evaluation_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(EVALUATION_TABLE)

spark.table(EVALUATION_TABLE).select(
    "model_name",
    "test_records",
    "test_pr_auc",
    "test_roc_auc",
    "test_f1"
).show(truncate=False)

print("Evaluation results saved successfully.")
print("Final model evaluation complete.")

