# Databricks notebook source
# Import libraries and configure training

import mlflow

from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    VectorAssembler
)
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator

CATALOG = "workspace"
SCHEMA = "flight_delay_prediction"

FEATURES_TABLE = f"{CATALOG}.{SCHEMA}.flight_features"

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

# Configure MLflow experiment

EXPERIMENT_NAME = "/Shared/flight-delay-prediction-experiments"

experiment = mlflow.set_experiment(EXPERIMENT_NAME)

print(f"MLflow experiment: {experiment.name}")
print(f"Experiment ID: {experiment.experiment_id}")
print(f"Lifecycle stage: {experiment.lifecycle_stage}")

# COMMAND ----------

# Load training and validation datasets

df = spark.table(FEATURES_TABLE)

train_df = df.filter(F.col("dataset_split") == "train")

validation_df = df.filter(
    F.col("dataset_split") == "validation"
)

train_count = train_df.count()
validation_count = validation_df.count()

print(f"Training records: {train_count:,}")
print(f"Validation records: {validation_count:,}")

# COMMAND ----------

# Establish a majority-class baseline

train_delay_rate = train_df.agg(
    F.avg("label")
).first()[0]

validation_delay_rate = validation_df.agg(
    F.avg("label")
).first()[0]

baseline_accuracy = 1 - validation_delay_rate

print(f"Training delay rate: {train_delay_rate:.4f}")
print(f"Validation delay rate: {validation_delay_rate:.4f}")
print(f"Baseline accuracy: {baseline_accuracy:.4f}")

with mlflow.start_run(run_name="majority_class_baseline"):

    mlflow.log_param("model_type", "always_predict_no_delay")

    mlflow.log_metrics({
        "val_accuracy": baseline_accuracy,
        "val_precision": 0.0,
        "val_recall": 0.0,
        "val_f1": 0.0,
        "val_positive_rate": validation_delay_rate
    })

    # COMMAND ----------

# Build the feature preprocessing pipeline

indexed_columns = [
    f"{column}_index"
    for column in CATEGORICAL_FEATURES
]

encoded_columns = [
    f"{column}_encoded"
    for column in CATEGORICAL_FEATURES
]

indexer = StringIndexer(
    inputCols=CATEGORICAL_FEATURES,
    outputCols=indexed_columns,
    handleInvalid="keep"
)

encoder = OneHotEncoder(
    inputCols=indexed_columns,
    outputCols=encoded_columns,
    handleInvalid="keep"
)

assembler = VectorAssembler(
    inputCols=encoded_columns + NUMERICAL_FEATURES,
    outputCol="features"
)

# COMMAND ----------

# Configure the logistic regression model

lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    maxIter=20,
    regParam=0.01,
    elasticNetParam=0.0
)

lr_pipeline = Pipeline(
    stages=[
        indexer,
        encoder,
        assembler,
        lr
    ]
)

# COMMAND ----------

# Define classification evaluation metrics

def evaluate_predictions(predictions):

    roc_evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC"
    )

    pr_evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderPR"
    )

    roc_auc = roc_evaluator.evaluate(predictions)
    pr_auc = pr_evaluator.evaluate(predictions)

    counts = predictions.agg(
        F.sum(F.when(
            (F.col("label") == 1) &
            (F.col("prediction") == 1), 1
        ).otherwise(0)).alias("tp"),

        F.sum(F.when(
            (F.col("label") == 0) &
            (F.col("prediction") == 0), 1
        ).otherwise(0)).alias("tn"),

        F.sum(F.when(
            (F.col("label") == 0) &
            (F.col("prediction") == 1), 1
        ).otherwise(0)).alias("fp"),

        F.sum(F.when(
            (F.col("label") == 1) &
            (F.col("prediction") == 0), 1
        ).otherwise(0)).alias("fn")
    ).first()

    tp = counts["tp"]
    tn = counts["tn"]
    fp = counts["fp"]
    fn = counts["fn"]

    accuracy = (tp + tn) / (tp + tn + fp + fn)

    precision = tp / (tp + fp) if tp + fp else 0.0

    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "val_accuracy": accuracy,
        "val_precision": precision,
        "val_recall": recall,
        "val_f1": f1,
        "val_roc_auc": roc_auc,
        "val_pr_auc": pr_auc
    }

# COMMAND ----------

# Train and evaluate logistic regression

with mlflow.start_run(run_name="logistic_regression"):

    mlflow.log_params({
        "model_type": "logistic_regression",
        "training_records": train_count,
        "validation_records": validation_count,
        "max_iter": 20,
        "reg_param": 0.01,
        "elastic_net_param": 0.0
    })

    print("Training logistic regression...")

    lr_model = lr_pipeline.fit(train_df)

    print("Generating validation predictions...")

    lr_predictions = lr_model.transform(validation_df)

    lr_metrics = evaluate_predictions(lr_predictions)

    mlflow.log_metrics(lr_metrics)

    print("\nLogistic regression validation results:")

    for metric, value in lr_metrics.items():
        print(f"{metric}: {value:.4f}")

print("Logistic regression experiment complete.")

# COMMAND ----------

# Configure the random forest model

from pyspark.ml.classification import RandomForestClassifier

rf = RandomForestClassifier(
    featuresCol="features",
    labelCol="label",
    numTrees=30,
    maxDepth=7,
    minInstancesPerNode=20,
    seed=42
)

rf_pipeline = Pipeline(
    stages=[
        indexer,
        encoder,
        assembler,
        rf
    ]
)

# COMMAND ----------

# Train and evaluate random forest

with mlflow.start_run(run_name="random_forest"):

    mlflow.log_params({
        "model_type": "random_forest",
        "training_records": train_count,
        "validation_records": validation_count,
        "num_trees": 30,
        "max_depth": 7,
        "min_instances_per_node": 20,
        "seed": 42
    })

    print("Training random forest...")

    rf_model = rf_pipeline.fit(train_df)

    print("Generating validation predictions...")

    rf_predictions = rf_model.transform(validation_df)

    rf_metrics = evaluate_predictions(rf_predictions)

    mlflow.log_metrics(rf_metrics)

    print("\nRandom forest validation results:")

    for metric, value in rf_metrics.items():
        print(f"{metric}: {value:.4f}")

print("Random forest experiment complete.")

# COMMAND ----------

# Compare validation performance and select the best model

comparison_df = spark.createDataFrame([
    ("logistic_regression", *lr_metrics.values()),
    ("random_forest", *rf_metrics.values())
], schema=[
    "model",
    *lr_metrics.keys()
])

comparison_df.orderBy(
    F.desc("val_pr_auc")
).show(truncate=False)

if rf_metrics["val_pr_auc"] > lr_metrics["val_pr_auc"]:

    selected_model_name = "random_forest"
    selected_model = rf_model
    selected_predictions = rf_predictions

else:

    selected_model_name = "logistic_regression"
    selected_model = lr_model
    selected_predictions = lr_predictions

print(f"Selected model: {selected_model_name}")

# COMMAND ----------

# Evaluate alternative classification thresholds

from pyspark.ml.functions import vector_to_array

thresholds = [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50
]

threshold_df = spark.createDataFrame(
    [(t,) for t in thresholds],
    ["threshold"]
)

scored_df = selected_predictions.select(
    "label",
    vector_to_array("probability")[1].alias("delay_score")
)

threshold_predictions = (
    scored_df
    .crossJoin(F.broadcast(threshold_df))
    .withColumn(
        "predicted_label",
        F.when(
            F.col("delay_score") >= F.col("threshold"),
            1
        ).otherwise(0)
    )
)

threshold_results = threshold_predictions.groupBy(
    "threshold"
).agg(

    F.sum(
        F.when(
            (F.col("label") == 1) &
            (F.col("predicted_label") == 1),
            1
        ).otherwise(0)
    ).alias("tp"),

    F.sum("predicted_label").alias("predicted_positives"),

    F.sum("label").alias("actual_positives")
)

threshold_results = (
    threshold_results
    .withColumn(
        "precision",
        F.when(
            F.col("predicted_positives") > 0,
            F.col("tp") / F.col("predicted_positives")
        ).otherwise(0.0)
    )
    .withColumn(
        "recall",
        F.col("tp") / F.col("actual_positives")
    )
    .withColumn(
        "f1",
        F.when(
            F.col("precision") + F.col("recall") > 0,
            2 * F.col("precision") * F.col("recall") /
            (F.col("precision") + F.col("recall"))
        ).otherwise(0.0)
    )
)

threshold_results.orderBy("threshold").show()

# COMMAND ----------

# Select the classification threshold with the highest F1

best_threshold_row = threshold_results.orderBy(
    F.desc("f1"),
    F.desc("threshold")
).first()

best_threshold = best_threshold_row["threshold"]

print(f"Selected model: {selected_model_name}")
print(f"Selected threshold: {best_threshold:.2f}")
print(f"Validation precision: {best_threshold_row['precision']:.4f}")
print(f"Validation recall: {best_threshold_row['recall']:.4f}")
print(f"Validation F1: {best_threshold_row['f1']:.4f}")

with mlflow.start_run(run_name="threshold_selection"):

    mlflow.log_params({
        "selected_model": selected_model_name,
        "classification_threshold": best_threshold,
        "selection_metric": "f1"
    })

    mlflow.log_metrics({
        "val_precision": best_threshold_row["precision"],
        "val_recall": best_threshold_row["recall"],
        "val_f1": best_threshold_row["f1"]
    })

print("Threshold selection complete.")

# COMMAND ----------

# Configure model storage

import mlflow.spark

MODEL_SELECTION_TABLE = (
    f"{CATALOG}.{SCHEMA}.model_selection"
)

MODEL_VOLUME = (
    f"{CATALOG}.{SCHEMA}.model_artifacts"
)

MODEL_VOLUME_PATH = (
    f"/Volumes/{CATALOG}/{SCHEMA}/model_artifacts"
)

spark.sql(
    f"CREATE VOLUME IF NOT EXISTS {MODEL_VOLUME}"
)

print(f"Model storage volume: {MODEL_VOLUME_PATH}")

# COMMAND ----------

# Save the selected model to MLflow

selected_metrics = (
    rf_metrics
    if selected_model_name == "random_forest"
    else lr_metrics
)

with mlflow.start_run(run_name="selected_model") as run:

    mlflow.log_params({
        "model_type": selected_model_name,
        "decision_threshold": best_threshold
    })

    mlflow.log_metrics({
        "val_pr_auc": selected_metrics["val_pr_auc"],
        "val_roc_auc": selected_metrics["val_roc_auc"],
        "val_precision": best_threshold_row["precision"],
        "val_recall": best_threshold_row["recall"],
        "val_f1": best_threshold_row["f1"]
    })

    model_info = mlflow.spark.log_model(
        spark_model=selected_model,
        artifact_path="model",
        dfs_tmpdir=MODEL_VOLUME_PATH
    )

    model_uri = model_info.model_uri
    model_run_id = run.info.run_id

print(f"Saved model: {selected_model_name}")
print(f"Decision threshold: {best_threshold:.2f}")
print(f"Model URI: {model_uri}")
print(f"MLflow run ID: {model_run_id}")

# COMMAND ----------

# Verify that the saved model can be loaded

loaded_model = mlflow.spark.load_model(
    model_uri,
    dfs_tmpdir=MODEL_VOLUME_PATH
)

sample_predictions = loaded_model.transform(
    validation_df.limit(5)
)

sample_predictions = (
    sample_predictions
    .withColumn(
        "delay_probability",
        vector_to_array("probability")[1]
    )
    .withColumn(
        "predicted_delay",
        F.when(
            F.col("delay_probability") >= best_threshold,
            1
        ).otherwise(0)
    )
)

sample_predictions.select(
    "label",
    "delay_probability",
    "predicted_delay"
).show(truncate=False)

print("Model loading verification successful.")

# COMMAND ----------

# Save model selection metadata to Delta Lake

model_selection_df = spark.createDataFrame(
    [
        (
            selected_model_name,
            model_uri,
            model_run_id,
            float(best_threshold),
            float(selected_metrics["val_pr_auc"]),
            float(selected_metrics["val_roc_auc"]),
            float(best_threshold_row["f1"])
        )
    ],
    schema="""
        model_name STRING,
        model_uri STRING,
        mlflow_run_id STRING,
        decision_threshold DOUBLE,
        val_pr_auc DOUBLE,
        val_roc_auc DOUBLE,
        val_f1 DOUBLE
    """
)

model_selection_df = model_selection_df.withColumn(
    "selected_at",
    F.current_timestamp()
)

model_selection_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(MODEL_SELECTION_TABLE)

spark.table(MODEL_SELECTION_TABLE).show(
    truncate=False
)

print("Model selection metadata saved successfully.")
print("Model training complete.")

