# Databricks notebook source

# Import libraries and define configuration

import mlflow
import mlflow.spark

from datetime import date

from pyspark.sql import functions as F

from pyspark.ml.functions import vector_to_array

from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator
)


DATABASE = "workspace.flight_delay_prediction_v2"

FEATURES_TABLE = f"{DATABASE}.gold_flight_features"

MODEL_SELECTION_TABLE = f"{DATABASE}.model_selection"

PREDICTIONS_TABLE = f"{DATABASE}.flight_predictions"

EVALUATION_TABLE = f"{DATABASE}.model_evaluation"

MODEL_VOLUME_PATH = (
    "/Volumes/workspace/"
    "flight_delay_prediction_v2/model_artifacts"
)

EXPERIMENT_NAME = (
    "/Shared/flight-delay-prediction-v2-experiments"
)

EXPECTED_TEST_START = date(2025, 11, 1)

EXPECTED_TEST_END = date(2025, 12, 31)


# COMMAND ----------

# Configure the MLflow evaluation experiment

mlflow.set_experiment(EXPERIMENT_NAME)

print(f"MLflow experiment: {EXPERIMENT_NAME}")


# COMMAND ----------

# Retrieve the persisted model selection metadata

selection_records = (

    spark.table(MODEL_SELECTION_TABLE)

    .limit(2)

    .collect()

)

if len(selection_records) != 1:

    raise RuntimeError(
        "Expected exactly one selected model record."
    )

selection = selection_records[0]

model_name = selection["model_name"]

model_uri = selection["model_uri"]

training_run_id = selection["mlflow_run_id"]

decision_threshold = float(
    selection["decision_threshold"]
)

if not 0 <= decision_threshold <= 1:

    raise RuntimeError(
        "Invalid persisted decision threshold."
    )

print(f"Selected model: {model_name}")

print(f"Decision threshold: {decision_threshold:.2f}")

print(f"Training run ID: {training_run_id}")


# COMMAND ----------

# Load the independently persisted Spark ML model

model = mlflow.spark.load_model(

    model_uri,

    dfs_tmpdir=MODEL_VOLUME_PATH

)

print("Persisted model loaded successfully.")


# COMMAND ----------

# Load the Gold feature dataset and validate split counts

features_df = spark.table(FEATURES_TABLE)

split_counts = {

    row["dataset_split"]: row["count"]

    for row in (

        features_df

        .groupBy("dataset_split")

        .count()

        .collect()

    )

}

if (
    split_counts.get("train")
    != selection["training_records"]
):

    raise RuntimeError(
        "Current training record count differs "
        "from the selected model metadata."
    )

if (
    split_counts.get("validation")
    != selection["validation_records"]
):

    raise RuntimeError(
        "Current validation record count differs "
        "from the selected model metadata."
    )

print("Training and validation counts verified.")


# COMMAND ----------

# Load the independent November-December test dataset

test_df = (

    features_df

    .filter(
        F.col("dataset_split") == "test"
    )

)

test_summary = test_df.agg(

    F.count("*").alias("records"),

    F.min("flight_date").alias("start_date"),

    F.max("flight_date").alias("end_date")

).first()

test_count = test_summary["records"]

test_start_date = test_summary["start_date"]

test_end_date = test_summary["end_date"]

if test_count == 0:

    raise RuntimeError(
        "The test dataset is empty."
    )

if (

    test_start_date != EXPECTED_TEST_START

    or

    test_end_date != EXPECTED_TEST_END

):

    raise RuntimeError(
        "Unexpected test dataset date range."
    )

print(f"Test records: {test_count:,}")

print(f"Start date: {test_start_date}")

print(f"End date: {test_end_date}")


# COMMAND ----------

# Generate independent test predictions using the saved model

scored_df = (

    model.transform(test_df)

    .withColumn(

        "delay_probability",

        vector_to_array(
            "probability"
        )[1]

    )

    .withColumn(

        "predicted_delay",

        F.when(

            F.col("delay_probability")
            >= decision_threshold,

            1

        ).otherwise(0)

    )

)


# COMMAND ----------

# Select test prediction outputs and model lineage metadata

predictions_df = (

    scored_df

    .select(

        "flight_date",

        "flight_number",

        "airline",

        "origin",

        "destination",

        "origin_airport_name",

        "destination_airport_name",

        "origin_region",

        "destination_region",

        "source_file",

        "record_hash",

        "label",

        "delay_probability",

        "predicted_delay"

    )

    .withColumn(

        "model_name",

        F.lit(model_name)

    )

    .withColumn(

        "training_run_id",

        F.lit(training_run_id)

    )

    .withColumn(

        "decision_threshold",

        F.lit(decision_threshold)

    )

)


# COMMAND ----------

# Persist the test prediction table

(

    predictions_df.write

    .format("delta")

    .mode("overwrite")

    .saveAsTable(PREDICTIONS_TABLE)

)

predictions_df = spark.table(
    PREDICTIONS_TABLE
)

print("Test predictions saved successfully.")


# COMMAND ----------

# Compute test confusion counts and validate prediction quality

invalid_prediction_condition = (

    F.col("label").isNull()

    |

    (~F.col("label").isin(0, 1))

    |

    F.col("predicted_delay").isNull()

    |

    (~F.col("predicted_delay").isin(0, 1))

    |

    F.col("delay_probability").isNull()

    |

    F.isnan(F.col("delay_probability"))

    |

    (
        ~F.col("delay_probability").between(
            0.0,
            1.0
        )
    )

)

counts = predictions_df.agg(

    F.count("*").alias("records"),

    F.count(
        F.when(

            (F.col("label") == 1)

            &

            (F.col("predicted_delay") == 1),

            1

        )
    ).alias("tp"),

    F.count(
        F.when(

            (F.col("label") == 0)

            &

            (F.col("predicted_delay") == 0),

            1

        )
    ).alias("tn"),

    F.count(
        F.when(

            (F.col("label") == 0)

            &

            (F.col("predicted_delay") == 1),

            1

        )
    ).alias("fp"),

    F.count(
        F.when(

            (F.col("label") == 1)

            &

            (F.col("predicted_delay") == 0),

            1

        )
    ).alias("fn"),

    F.count(
        F.when(

            invalid_prediction_condition,

            1

        )
    ).alias("invalid_predictions")

).first()

prediction_count = counts["records"]

tp = counts["tp"]

tn = counts["tn"]

fp = counts["fp"]

fn = counts["fn"]

invalid_predictions = counts[
    "invalid_predictions"
]

if prediction_count != test_count:

    raise RuntimeError(
        "Test prediction record count mismatch."
    )

if tp + tn + fp + fn != test_count:

    raise RuntimeError(
        "Confusion matrix counts do not reconcile."
    )

if invalid_predictions > 0:

    raise RuntimeError(
        "Invalid test predictions detected."
    )

print("Test prediction reconciliation successful.")


# COMMAND ----------

# Calculate final classification metrics

accuracy = (
    (tp + tn) / test_count
)

precision = (
    tp / (tp + fp)
    if tp + fp > 0
    else 0.0
)

recall = (
    tp / (tp + fn)
    if tp + fn > 0
    else 0.0
)

f1 = (
    2 * precision * recall
    / (precision + recall)
    if precision + recall > 0
    else 0.0
)

positive_rate = (
    (tp + fn) / test_count
)

baseline_accuracy = (
    1 - positive_rate
)


# COMMAND ----------

# Calculate score-ranking evaluation metrics

roc_evaluator = BinaryClassificationEvaluator(

    rawPredictionCol="delay_probability",

    labelCol="label",

    metricName="areaUnderROC"

)

pr_evaluator = BinaryClassificationEvaluator(

    rawPredictionCol="delay_probability",

    labelCol="label",

    metricName="areaUnderPR"

)

roc_auc = roc_evaluator.evaluate(
    predictions_df
)

pr_auc = pr_evaluator.evaluate(
    predictions_df
)

test_metrics = {

    "test_accuracy": float(accuracy),

    "test_precision": float(precision),

    "test_recall": float(recall),

    "test_f1": float(f1),

    "test_roc_auc": float(roc_auc),

    "test_pr_auc": float(pr_auc),

    "test_positive_rate": float(positive_rate),

    "test_baseline_accuracy": float(
        baseline_accuracy
    )

}


# COMMAND ----------

# Log the independent test evaluation in MLflow

with mlflow.start_run(
    run_name="final_test_evaluation"
) as run:

    mlflow.log_params({

        "model_name": model_name,

        "model_uri": model_uri,

        "training_run_id": training_run_id,

        "decision_threshold": decision_threshold,

        "test_records": test_count,

        "test_start_date": str(test_start_date),

        "test_end_date": str(test_end_date)

    })

    mlflow.log_metrics(test_metrics)

    mlflow.log_metrics({

        "true_positives": tp,

        "true_negatives": tn,

        "false_positives": fp,

        "false_negatives": fn

    })

    evaluation_run_id = run.info.run_id

print("Final test metrics logged to MLflow.")


# COMMAND ----------

# Persist final evaluation results and model lineage

evaluation_record = {

    "model_name": model_name,

    "model_uri": model_uri,

    "training_run_id": training_run_id,

    "evaluation_run_id": evaluation_run_id,

    "decision_threshold": decision_threshold,

    "test_records": test_count,

    "test_start_date": test_start_date,

    "test_end_date": test_end_date,

    "true_positives": tp,

    "true_negatives": tn,

    "false_positives": fp,

    "false_negatives": fn,

    **test_metrics

}

evaluation_df = (

    spark.createDataFrame(
        [evaluation_record]
    )

    .withColumn(

        "evaluated_at",

        F.current_timestamp()

    )

)

(

    evaluation_df.write

    .format("delta")

    .mode("overwrite")

    .saveAsTable(EVALUATION_TABLE)

)

print("Evaluation results saved successfully.")


# COMMAND ----------

# Display the final V2.0 test evaluation summary

print("=" * 64)

print("V2.0 INDEPENDENT TEST EVALUATION")

print("=" * 64)

print(f"Model: {model_name}")

print(f"Decision threshold: {decision_threshold:.2f}")

print(f"Test records: {test_count:,}")

print(f"Test start date: {test_start_date}")

print(f"Test end date: {test_end_date}")

print("\nConfusion matrix:")

print(f"True positives:  {tp:,}")

print(f"True negatives:  {tn:,}")

print(f"False positives: {fp:,}")

print(f"False negatives: {fn:,}")

print("\nFinal test evaluation metrics:")

for metric_name, value in test_metrics.items():

    print(f"{metric_name}: {value:.4f}")

print("\nPrediction reconciliation successful.")

print("Evaluation results saved.")

print("V2.0 final model evaluation complete.")

print("=" * 64)