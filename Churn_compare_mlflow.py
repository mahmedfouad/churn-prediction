import json
import os
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


DATA_PATH = Path(r"D:\DSD\Project\Churn\netflix_customer_churn.csv")
TRACKING_DB_PATH = Path(__file__).resolve().with_name("mlflow_v3.db")
SELECTION_METRIC = "f1"
RANDOM_STATE = 42
CV_SPLITS = 3

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


def load_and_split_data():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df.drop(columns=["Unnamed: 14", "Unnamed: 15"], errors="ignore", inplace=True)

    data = df.dropna(subset=["churned"]).copy()
    y = data["churned"].astype(int)
    X = data.drop(columns=["churned", "customer_id"], errors="ignore")

    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp
    )

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        numeric_cols,
        categorical_cols,
    )


def make_pipeline(numeric_cols, categorical_cols, classifier):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="mean")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )
    return Pipeline(
        [("preprocessor", preprocessor), ("classifier", classifier)]
    )


def evaluate_model(model, X, y):
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    classes = model.named_steps["classifier"].classes_
    positive_class_indices = np.flatnonzero(classes == 1)
    if len(positive_class_indices) != 1:
        raise ValueError("The fitted model does not contain a positive class labeled 1.")

    churn_probabilities = probabilities[:, positive_class_indices[0]]
    metrics = {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, churn_probabilities)),
    }
    report = classification_report(y, predictions, zero_division=0, output_dict=True)
    matrix = confusion_matrix(y, predictions, labels=[0, 1]).tolist()
    return metrics, report, matrix, churn_probabilities


def get_feature_importances(model, numeric_cols, categorical_cols):
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    encoded_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    categorical_pipeline = preprocessor.named_transformers_["categorical"]
    encoder = categorical_pipeline.named_steps["encoder"]
    original_names = list(numeric_cols)
    for column, categories in zip(categorical_cols, encoder.categories_):
        original_names.extend([column] * len(categories))

    if not (len(encoded_names) == len(original_names) == len(importances)):
        raise ValueError(
            "Feature names and importance values do not have matching lengths."
        )

    encoded_importances = pd.DataFrame(
        {
            "encoded_feature": encoded_names,
            "original_attribute": original_names,
            "importance": importances,
        }
    ).sort_values("importance", ascending=False)

    attribute_importances = (
        encoded_importances.groupby("original_attribute", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
    )
    return encoded_importances, attribute_importances


def log_json_artifact(data: dict[str, Any], artifact_name: str):
    with tempfile.TemporaryDirectory() as temp_dir:
        artifact_path = Path(temp_dir) / artifact_name
        artifact_path.write_text(
            json.dumps(data, indent=2, default=str), encoding="utf-8"
        )
        mlflow.log_artifact(str(artifact_path), artifact_path="reports")


def activate_experiment(experiment_name):
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(
            name=experiment_name,
            artifact_location=(TRACKING_DB_PATH.parent / "mlruns").as_uri(),
        )
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)


def run_experiment(
    model_name,
    pipeline,
    param_grid,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    numeric_cols,
    categorical_cols,
):
    activate_experiment(model_name)
    cv = StratifiedKFold(
        n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=SCORING,
        refit=SELECTION_METRIC,
        cv=cv,
        n_jobs=-1,
        return_train_score=False,
        error_score="raise",
    )

    with mlflow.start_run(run_name=model_name) as active_run:
        mlflow.set_tags(
            {
                "model_family": model_name,
                "selection_metric": SELECTION_METRIC,
                "cv_splits": str(CV_SPLITS),
            }
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        best_index = search.best_index_

        cv_metrics = {
            metric: float(search.cv_results_[f"mean_test_{metric}"][best_index])
            for metric in SCORING
        }
        validation_metrics, validation_report, validation_matrix, validation_probs = (
            evaluate_model(best_model, X_val, y_val)
        )
        test_metrics, test_report, test_matrix, test_probs = evaluate_model(
            best_model, X_test, y_test
        )

        mlflow.log_params(
            {name: str(value) for name, value in search.best_params_.items()}
        )
        for metric, value in cv_metrics.items():
            mlflow.log_metric(f"cv_{metric}", value)
        for metric, value in validation_metrics.items():
            mlflow.log_metric(f"validation_{metric}", value)
        for metric, value in test_metrics.items():
            mlflow.log_metric(f"test_{metric}", value)

        with tempfile.TemporaryDirectory() as temp_dir:
            for split_name, matrix in (
                ("validation", validation_matrix),
                ("test", test_matrix),
            ):
                confusion_frame = pd.DataFrame(
                    matrix,
                    index=["actual_0", "actual_1"],
                    columns=["predicted_0", "predicted_1"],
                )
                confusion_path = Path(temp_dir) / f"{split_name}_confusion_matrix.csv"
                confusion_frame.to_csv(confusion_path)
                mlflow.log_artifact(
                    str(confusion_path), artifact_path="confusion_matrices"
                )

                tn, fp, fn, tp = np.asarray(matrix).ravel()
                mlflow.log_metrics(
                    {
                        f"{split_name}_cm_tn": float(tn),
                        f"{split_name}_cm_fp": float(fp),
                        f"{split_name}_cm_fn": float(fn),
                        f"{split_name}_cm_tp": float(tp),
                    }
                )

        encoded_importances, attribute_importances = get_feature_importances(
            best_model, numeric_cols, categorical_cols
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            encoded_path = Path(temp_dir) / "encoded_feature_importances.csv"
            attribute_path = Path(temp_dir) / "attribute_importances.csv"
            encoded_importances.to_csv(encoded_path, index=False)
            attribute_importances.to_csv(attribute_path, index=False)
            mlflow.log_artifact(str(encoded_path), artifact_path="feature_importances")
            mlflow.log_artifact(str(attribute_path), artifact_path="feature_importances")

        report_data = {
            "model": model_name,
            "selection_metric": SELECTION_METRIC,
            "best_cv_score": cv_metrics[SELECTION_METRIC],
            "best_parameters": search.best_params_,
            "cv_metrics": cv_metrics,
            "validation": {
                "metrics": validation_metrics,
                "classification_report": validation_report,
                "confusion_matrix": validation_matrix,
            },
            "test": {
                "metrics": test_metrics,
                "classification_report": test_report,
                "confusion_matrix": test_matrix,
            },
        }
        log_json_artifact(report_data, "evaluation_report.json")

        input_example = X_train.head(5).copy()
        integer_columns = input_example.select_dtypes(include=["integer"]).columns
        input_example[integer_columns] = input_example[integer_columns].astype(
            "float64"
        )
        classifier = best_model.named_steps["classifier"]
        if isinstance(classifier, RandomForestClassifier):
            skops_trusted_types = ["numpy.dtype", "sklearn.tree._tree.Tree"]
        elif isinstance(classifier, XGBClassifier):
            skops_trusted_types = [
                "numpy.dtype",
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ]
        else:
            raise TypeError(
                f"Unsupported classifier for MLflow model logging: {type(classifier)}"
            )
        signature = infer_signature(
            input_example, best_model.predict(input_example)
        )
        mlflow.sklearn.log_model(
            sk_model=best_model,
            name="model",
            serialization_format="skops",
            skops_trusted_types=skops_trusted_types,
            signature=signature,
            input_example=input_example,
        )

        print(f"\n{model_name}")
        print(f"Best parameters: {search.best_params_}")
        print(f"Mean CV F1: {cv_metrics['f1']:.3f}")
        print(f"Validation metrics: {validation_metrics}")
        print(f"Validation confusion matrix:\n{validation_matrix}")
        print(
            "Validation predicted churn probability range: "
            f"{validation_probs.min():.3f}–{validation_probs.max():.3f}"
        )
        print(f"Test metrics: {test_metrics}")
        print(f"Test confusion matrix:\n{test_matrix}")
        print(
            "Test predicted churn probability range: "
            f"{test_probs.min():.3f}–{test_probs.max():.3f}"
        )
        print("Attribute importances:")
        print(attribute_importances.to_string(index=False))

        return {
            "run_id": active_run.info.run_id,
            "model_name": model_name,
            "cv_f1": cv_metrics["f1"],
        }


def main():
    if not TRACKING_DB_PATH.parent.is_dir():
        raise FileNotFoundError(
            f"MLflow tracking directory does not exist: {TRACKING_DB_PATH.parent}"
        )

    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI",
        f"sqlite:///{TRACKING_DB_PATH.as_posix()}",
    )
    mlflow.set_tracking_uri(tracking_uri)

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        numeric_cols,
        categorical_cols,
    ) = load_and_split_data()

    random_forest = make_pipeline(
        numeric_cols,
        categorical_cols,
        RandomForestClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    )
    random_forest_grid = {
        "classifier__n_estimators": [300, 500],
        "classifier__max_depth": [None, 10, 20],
        "classifier__min_samples_split": [2, 5],
        "classifier__min_samples_leaf": [1, 2],
        "classifier__max_features": ["sqrt", 0.8],
    }

    xgboost = make_pipeline(
        numeric_cols,
        categorical_cols,
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    )
    xgboost_grid = {
        "classifier__n_estimators": [400, 600],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__max_depth": [4, 8],
        "classifier__subsample": [0.7, 1.0],
        "classifier__colsample_bytree": [0.8],
        "classifier__reg_alpha": [0, 1],
        "classifier__reg_lambda": [1, 2],
        "classifier__scale_pos_weight": [1, 2],
    }

    results = [
        run_experiment(
            "Random forest",
            random_forest,
            random_forest_grid,
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            numeric_cols,
            categorical_cols,
        ),
        run_experiment(
            "XGBoost",
            xgboost,
            xgboost_grid,
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            numeric_cols,
            categorical_cols,
        ),
    ]

    winner = max(results, key=lambda result: result["cv_f1"])
    client = MlflowClient()
    for result in results:
        client.set_tag(
            result["run_id"],
            "selection.winner",
            str(result["run_id"] == winner["run_id"]).lower(),
        )
    print(
        f"\nSelected model by mean training CV F1: {winner['model_name']} "
        f"({winner['cv_f1']:.3f})"
    )
    print("MLflow experiments: Random forest, XGBoost")
    print(f"MLflow tracking URI: {tracking_uri}")


if __name__ == "__main__":
    main()
