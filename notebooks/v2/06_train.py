# Databricks notebook source

# Import libraries and define configuration

import mlflow
import mlflow.spark

from pyspark.sql import functions as F

from pyspark.ml import Pipeline

from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    VectorAssembler
)

from pyspark.ml.classification import (
    LogisticRegression,
    RandomForestClassifier
)

from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator
)

from pyspark.ml.functions import vector_to_array


DATABASE = "workspace.flight_delay_prediction_v2"

FEATURES_TABLE = f"{DATABASE}.gold_flight_features"

MODEL_SELECTION_TABLE = f"{DATABASE}.model_selection"

MODEL_VOLUME_PATH = (
    "/Volumes/workspace/"
    "flight_delay_prediction_v2/model_artifacts"
)

EXPERIMENT_NAME = (
    "/Shared/flight-delay-prediction-v2-experiments"
)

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

MODEL_COLUMNS = (
    CATEGORICAL_FEATURES
    + NUMERICAL_FEATURES
    + ["label"]
)


# COMMAND ----------

# Configure the V2.0 MLflow experiment

mlflow.set_experiment(EXPERIMENT_NAME)

print(f"MLflow experiment: {EXPERIMENT_NAME}")


# COMMAND ----------

# Load chronological training and validation datasets

features_df = spark.table(FEATURES_TABLE)

train_df = (

    features_df

    .filter(
        F.col("dataset_split") == "train"
    )

    .select(*MODEL_COLUMNS)

)

validation_df = (

    features_df

    .filter(
        F.col("dataset_split") == "validation"
    )

    .select(*MODEL_COLUMNS)

)

train_summary = train_df.agg(

    F.count("*").alias("records"),

    F.avg("label").alias("delay_rate")

).first()

validation_summary = validation_df.agg(

    F.count("*").alias("records"),

    F.avg("label").alias("delay_rate")

).first()

train_count = train_summary["records"]

validation_count = validation_summary["records"]

train_delay_rate = train_summary["delay_rate"]

validation_delay_rate = validation_summary["delay_rate"]

if train_count == 0 or validation_count == 0:

    raise RuntimeError(
        "Training or validation dataset is empty."
    )

print(f"Training records: {train_count:,}")

print(f"Validation records: {validation_count:,}")

print(f"Training delay rate: {train_delay_rate:.4f}")

print(f"Validation delay rate: {validation_delay_rate:.4f}")


# COMMAND ----------

# Establish and log a majority-class baseline

majority_label = (
    0 if train_delay_rate < 0.5 else 1
)

baseline_accuracy = (

    1 - validation_delay_rate

    if majority_label == 0

    else validation_delay_rate

)

baseline_precision = (

    validation_delay_rate

    if majority_label == 1

    else 0.0

)

baseline_recall = (

    1.0

    if majority_label == 1 and validation_delay_rate > 0

    else 0.0

)

baseline_f1 = (

    2 * baseline_precision * baseline_recall

    / (baseline_precision + baseline_recall)

    if baseline_precision + baseline_recall > 0

    else 0.0

)

with mlflow.start_run(
    run_name="majority_class_baseline"
):

    mlflow.log_params({

        "model_type": "majority_class_baseline",

        "majority_label": majority_label,

        "training_records": train_count,

        "validation_records": validation_count

    })

    mlflow.log_metrics({

        "val_accuracy": baseline_accuracy,

        "val_precision": baseline_precision,

        "val_recall": baseline_recall,

        "val_f1": baseline_f1,

        "val_positive_rate": validation_delay_rate

    })

print(f"Baseline accuracy: {baseline_accuracy:.4f}")


# COMMAND ----------

# Define a reusable Spark ML preprocessing pipeline

def build_pipeline(classifier):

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

        inputCols=(
            encoded_columns
            + NUMERICAL_FEATURES
        ),

        outputCol="features"

    )

    return Pipeline(
        stages=[
            indexer,
            encoder,
            assembler,
            classifier
        ]
    )


# COMMAND ----------

# Define a function for extracting model prediction scores

def score_predictions(model, data_df):

    return (

        model.transform(data_df)

        .withColumn(

            "delay_probability",

            vector_to_array(
                "probability"
            )[1]

        )

        .select(

            "label",

            "prediction",

            "delay_probability"

        )

    )


# COMMAND ----------

# Define reusable binary classification evaluation metrics

def evaluate_predictions(scored_df):

    counts = scored_df.agg(

        F.count("*").alias("records"),

        F.count(
            F.when(
                (F.col("label") == 1)
                &
                (F.col("prediction") == 1),
                1
            )
        ).alias("tp"),

        F.count(
            F.when(
                (F.col("label") == 0)
                &
                (F.col("prediction") == 0),
                1
            )
        ).alias("tn"),

        F.count(
            F.when(
                (F.col("label") == 0)
                &
                (F.col("prediction") == 1),
                1
            )
        ).alias("fp"),

        F.count(
            F.when(
                (F.col("label") == 1)
                &
                (F.col("prediction") == 0),
                1
            )
        ).alias("fn")

    ).first()

    tp = counts["tp"]

    tn = counts["tn"]

    fp = counts["fp"]

    fn = counts["fn"]

    records = counts["records"]

    if (
        records != validation_count
        or
        tp + tn + fp + fn != records
    ):

        raise RuntimeError(
            "Validation prediction counts do not reconcile."
        )

    accuracy = (
        (tp + tn) / records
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

    return {

        "val_accuracy": accuracy,

        "val_precision": precision,

        "val_recall": recall,

        "val_f1": f1,

        "val_roc_auc": roc_evaluator.evaluate(
            scored_df
        ),

        "val_pr_auc": pr_evaluator.evaluate(
            scored_df
        )

    }


# COMMAND ----------

# Define the two candidate Spark ML classifiers

candidates = {

    "logistic_regression": {

        "classifier": LogisticRegression(

            featuresCol="features",

            labelCol="label",

            maxIter=20,

            regParam=0.01,

            elasticNetParam=0.0

        ),

        "params": {

            "max_iter": 20,

            "reg_param": 0.01,

            "elastic_net_param": 0.0

        }

    },

    "random_forest": {

        "classifier": RandomForestClassifier(

            featuresCol="features",

            labelCol="label",

            numTrees=30,

            maxDepth=7,

            minInstancesPerNode=20,

            seed=42

        ),

        "params": {

            "num_trees": 30,

            "max_depth": 7,

            "min_instances_per_node": 20,

            "seed": 42

        }

    }

}


# COMMAND ----------

# Train and evaluate both candidate models

candidate_results = {}

for model_name, candidate in candidates.items():

    print(f"\nTraining {model_name}...")

    with mlflow.start_run(
        run_name=model_name
    ) as run:

        mlflow.log_params({

            "model_type": model_name,

            "feature_table": FEATURES_TABLE,

            "training_records": train_count,

            "validation_records": validation_count

        })

        mlflow.log_params(
            candidate["params"]
        )

        pipeline = build_pipeline(
            candidate["classifier"]
        )

        fitted_model = pipeline.fit(
            train_df
        )

        print(
            f"Generating validation predictions "
            f"for {model_name}..."
        )

        scored_df = score_predictions(
            fitted_model,
            validation_df
        )

        metrics = evaluate_predictions(
            scored_df
        )

        mlflow.log_metrics(metrics)

        candidate_results[model_name] = {

            "model": fitted_model,

            "metrics": metrics,

            "run_id": run.info.run_id

        }

        for metric_name, value in metrics.items():

            print(f"{metric_name}: {value:.4f}")


# COMMAND ----------

# Select the candidate with the highest validation PR-AUC

selected_model_name = max(

    candidate_results,

    key=lambda name: (

        candidate_results[name]
        ["metrics"]
        ["val_pr_auc"]

    )

)

selected_result = candidate_results[
    selected_model_name
]

selected_model = selected_result["model"]

selected_metrics = selected_result["metrics"]

print(f"Selected model: {selected_model_name}")

print(
    f"Validation PR-AUC: "
    f"{selected_metrics['val_pr_auc']:.4f}"
)


# COMMAND ----------

# Generate positive-class validation scores for threshold tuning

selected_predictions_df = (
    score_predictions(
        selected_model,
        validation_df
    )
)

thresholds = [
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50
]

threshold_df = spark.createDataFrame(

    [(threshold,) for threshold in thresholds],

    ["threshold"]

)


# COMMAND ----------

# Evaluate candidate classification thresholds

threshold_predictions_df = (

    selected_predictions_df

    .select(
        "label",
        "delay_probability"
    )

    .crossJoin(
        F.broadcast(threshold_df)
    )

    .withColumn(

        "predicted_delay",

        F.when(
            F.col("delay_probability")
            >= F.col("threshold"),
            1
        ).otherwise(0)

    )

)

threshold_results_df = (

    threshold_predictions_df

    .groupBy("threshold")

    .agg(

        F.count(
            F.when(
                (F.col("label") == 1)
                &
                (F.col("predicted_delay") == 1),
                1
            )
        ).alias("true_positives"),

        F.sum("predicted_delay").alias(
            "predicted_positives"
        ),

        F.sum("label").alias(
            "actual_positives"
        )

    )

    .withColumn(

        "precision",

        F.when(

            F.col("predicted_positives") > 0,

            F.col("true_positives")
            / F.col("predicted_positives")

        ).otherwise(0.0)

    )

    .withColumn(

        "recall",

        F.when(

            F.col("actual_positives") > 0,

            F.col("true_positives")
            / F.col("actual_positives")

        ).otherwise(0.0)

    )

    .withColumn(

        "f1",

        F.when(

            F.col("precision") + F.col("recall") > 0,

            2
            * F.col("precision")
            * F.col("recall")
            / (
                F.col("precision")
                + F.col("recall")
            )

        ).otherwise(0.0)

    )

)

threshold_results = (
    threshold_results_df
    .orderBy("threshold")
    .collect()
)

print("\nValidation threshold comparison:")

for row in threshold_results:

    print(
        f"Threshold: {row['threshold']:.2f} | "
        f"Precision: {row['precision']:.4f} | "
        f"Recall: {row['recall']:.4f} | "
        f"F1: {row['f1']:.4f}"
    )

best_threshold_result = max(

    threshold_results,

    key=lambda row: (
        row["f1"],
        row["threshold"]
    )

)

decision_threshold = float(
    best_threshold_result["threshold"]
)

optimized_precision = float(
    best_threshold_result["precision"]
)

optimized_recall = float(
    best_threshold_result["recall"]
)

optimized_f1 = float(
    best_threshold_result["f1"]
)


# COMMAND ----------

# Log the selected classification threshold

with mlflow.start_run(
    run_name="threshold_selection"
):

    mlflow.log_params({

        "selected_model": selected_model_name,

        "decision_threshold": decision_threshold,

        "selection_metric": "validation_f1"

    })

    mlflow.log_metrics({

        "val_precision": optimized_precision,

        "val_recall": optimized_recall,

        "val_f1": optimized_f1,

        "val_pr_auc": selected_metrics["val_pr_auc"],

        "val_roc_auc": selected_metrics["val_roc_auc"]

    })

print(f"Selected threshold: {decision_threshold:.2f}")

print(f"Optimized validation F1: {optimized_f1:.4f}")


# COMMAND ----------

# Save the selected fitted Spark ML pipeline

with mlflow.start_run(
    run_name="selected_model"
) as run:

    mlflow.log_params({

        "model_type": selected_model_name,

        "decision_threshold": decision_threshold,

        "feature_table": FEATURES_TABLE,

        "training_records": train_count,

        "validation_records": validation_count,

        "candidate_run_id": selected_result["run_id"]

    })

    mlflow.log_metrics({

        "val_precision": optimized_precision,

        "val_recall": optimized_recall,

        "val_f1": optimized_f1,

        "val_pr_auc": selected_metrics["val_pr_auc"],

        "val_roc_auc": selected_metrics["val_roc_auc"]

    })

    model_info = mlflow.spark.log_model(

        spark_model=selected_model,

        artifact_path="model",

        dfs_tmpdir=MODEL_VOLUME_PATH

    )

    model_uri = model_info.model_uri

    selected_run_id = run.info.run_id

print(f"Saved model: {selected_model_name}")

print(f"Model URI: {model_uri}")


# COMMAND ----------

# Verify that the persisted model can be independently loaded

loaded_model = mlflow.spark.load_model(

    model_uri,

    dfs_tmpdir=MODEL_VOLUME_PATH

)

verification_df = (

    score_predictions(

        loaded_model,

        validation_df.limit(5)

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

verification_df.select(

    "label",

    "delay_probability",

    "predicted_delay"

).show(truncate=False)

print("Model loading verification successful.")


# COMMAND ----------

# Persist model selection metadata for independent test evaluation

model_selection_df = spark.createDataFrame(

    [

        (

            selected_model_name,

            model_uri,

            selected_run_id,

            decision_threshold,

            float(selected_metrics["val_pr_auc"]),

            float(selected_metrics["val_roc_auc"]),

            optimized_f1,

            train_count,

            validation_count

        )

    ],

    schema="""

        model_name STRING,

        model_uri STRING,

        mlflow_run_id STRING,

        decision_threshold DOUBLE,

        val_pr_auc DOUBLE,

        val_roc_auc DOUBLE,

        val_f1 DOUBLE,

        training_records BIGINT,

        validation_records BIGINT

    """

).withColumn(

    "selected_at",

    F.current_timestamp()

)

(

    model_selection_df.write

    .format("delta")

    .mode("overwrite")

    .saveAsTable(MODEL_SELECTION_TABLE)

)

print("Model selection metadata saved successfully.")


# COMMAND ----------

# Display the final V2.0 training execution summary

print("=" * 64)

print("V2.0 MODEL TRAINING SUMMARY")

print("=" * 64)

print(f"Training records: {train_count:,}")

print(f"Validation records: {validation_count:,}")

print(f"Training delay rate: {train_delay_rate:.4f}")

print(f"Validation delay rate: {validation_delay_rate:.4f}")

print(f"Baseline accuracy: {baseline_accuracy:.4f}")

print("\nModel comparison at default threshold:")

print(
    f"{'Model':<24}"
    f"{'ROC-AUC':>10}"
    f"{'PR-AUC':>10}"
    f"{'F1':>10}"
)

for model_name, result in candidate_results.items():

    metrics = result["metrics"]

    print(
        f"{model_name:<24}"
        f"{metrics['val_roc_auc']:>10.4f}"
        f"{metrics['val_pr_auc']:>10.4f}"
        f"{metrics['val_f1']:>10.4f}"
    )

print(f"\nSelected model: {selected_model_name}")

print(f"Decision threshold: {decision_threshold:.2f}")

print(
    f"Default validation F1: "
    f"{selected_metrics['val_f1']:.4f}"
)

print(f"Optimized validation F1: {optimized_f1:.4f}")

print(f"Optimized precision: {optimized_precision:.4f}")

print(f"Optimized recall: {optimized_recall:.4f}")

print("\nModel persistence verified.")

print("Model selection metadata saved.")

print("V2.0 model training complete.")

print("=" * 64)