"""
Train and compare models, tune hyperparameters, save best Pipeline + metrics.

Run: python -m src.train
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    RandomizedSearchCV,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    BEST_MODEL_PATH,
    CV_FOLDS,
    FEATURE_IMPORTANCE_PATH,
    METRICS_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.data_loader import load_features_and_target, load_raw_data
from src.evaluate import plot_roc_curve, print_evaluation_report, save_metrics_json
from src.feature_importance_utils import plot_feature_importance
from src.preprocessing import build_preprocessor

logger = logging.getLogger(__name__)

# Optional XGBoost
try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    XGBClassifier = None  # type: ignore


def build_model_candidates() -> Dict[str, Any]:
    """Return name -> unfitted classifier instances."""
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            solver="lbfgs",
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=12,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
        ),
    }
    if HAS_XGB:
        models["xgboost"] = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            verbosity=0,
        )
    return models


def make_full_pipeline(classifier) -> Pipeline:
    """Preprocessor + classifier in one sklearn Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def cross_validate_model(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int = CV_FOLDS,
) -> Dict[str, float]:
    """Stratified K-fold ROC-AUC and F1 (mean ± std)."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    roc_aucs = cross_val_score(
        pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1
    )
    f1s = cross_val_score(pipe, X, y, cv=cv, scoring="f1", n_jobs=-1)
    return {
        "cv_roc_auc_mean": float(np.mean(roc_aucs)),
        "cv_roc_auc_std": float(np.std(roc_aucs)),
        "cv_f1_mean": float(np.mean(f1s)),
        "cv_f1_std": float(np.std(f1s)),
    }


def fit_and_evaluate_on_holdout(
    name: str,
    pipe: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Fit pipeline on train, evaluate on test."""
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    report = print_evaluation_report(name, y_test.values, y_pred, y_proba)
    return pipe, report


def hyperparameter_search(
    best_name: str,
    base_pipe: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 25,
) -> Pipeline:
    """
    RandomizedSearchCV on the best model family (faster than full grid on large data).
    """
    clf = base_pipe.named_steps["classifier"]
    param_distributions: Dict[str, List[Any]]

    if best_name == "logistic_regression":
        param_distributions = {
            "classifier__C": [0.01, 0.1, 1.0, 10.0],
            "classifier__solver": ["lbfgs", "saga"],
        }
    elif best_name == "decision_tree":
        param_distributions = {
            "classifier__max_depth": [8, 12, 16, 24, None],
            "classifier__min_samples_leaf": [5, 10, 20, 50],
        }
    elif best_name == "random_forest":
        param_distributions = {
            "classifier__n_estimators": [100, 200, 400],
            "classifier__max_depth": [10, 20, 30, None],
            "classifier__min_samples_leaf": [1, 2, 5],
        }
    elif best_name == "gradient_boosting":
        param_distributions = {
            "classifier__n_estimators": [100, 200, 300],
            "classifier__max_depth": [3, 5, 7],
            "classifier__learning_rate": [0.05, 0.1, 0.15],
        }
    elif best_name == "xgboost" and HAS_XGB:
        param_distributions = {
            "classifier__n_estimators": [100, 200, 300],
            "classifier__max_depth": [4, 6, 8],
            "classifier__learning_rate": [0.03, 0.06, 0.1],
            "classifier__subsample": [0.8, 0.9, 1.0],
        }
    else:
        logger.info("No param grid for %s; returning base pipeline.", best_name)
        return base_pipe

    search = RandomizedSearchCV(
        estimator=clone(base_pipe),
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    logger.info(
        "Best params for %s: %s | best CV ROC-AUC: %.4f",
        best_name,
        search.best_params_,
        search.best_score_,
    )
    return search.best_estimator_


def run_training(
    data_path: Path | None = None,
    skip_tuning: bool = False,
    tuning_iterations: int = 25,
) -> None:
    """Full training workflow: load → split → CV → compare → tune → save."""
    df = load_raw_data(data_path)
    X, y = load_features_and_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    candidates = build_model_candidates()
    all_results: List[Dict[str, Any]] = []
    fitted_pipes: Dict[str, Pipeline] = {}

    for name, clf in candidates.items():
        pipe = make_full_pipeline(clf)
        logger.info("Cross-validating %s ...", name)
        cv_metrics = cross_validate_model(pipe, X_train, y_train)
        pipe_fitted, test_report = fit_and_evaluate_on_holdout(
            name, pipe, X_train, y_train, X_test, y_test
        )
        fitted_pipes[name] = pipe_fitted
        combined = {
            "name": name,
            "cv": cv_metrics,
            "metrics": test_report,
        }
        all_results.append(combined)

    comparison_rows = []
    for r in all_results:
        m = r["metrics"]["metrics"]
        comparison_rows.append(
            {
                "model": r["name"],
                "test_roc_auc": m["roc_auc"],
                "test_f1": m["f1"],
                "test_precision": m["precision"],
                "test_recall": m["recall"],
                "cv_roc_auc_mean": r["cv"]["cv_roc_auc_mean"],
            }
        )
    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        "test_roc_auc", ascending=False
    )
    logger.info("Model comparison (by test ROC-AUC):\n%s", comparison_df.to_string())

    best_name = comparison_df.iloc[0]["model"]
    logger.info("Selected best model by test ROC-AUC: %s", best_name)

    best_pipe = fitted_pipes[best_name]
    if not skip_tuning:
        logger.info("Tuning hyperparameters for %s ...", best_name)
        best_pipe = hyperparameter_search(
            best_name,
            make_full_pipeline(candidates[best_name]),
            X_train,
            y_train,
            n_iter=tuning_iterations,
        )
        # RandomizedSearchCV already fits best_estimator_ on full training set

    y_pred = best_pipe.predict(X_test)
    y_proba = best_pipe.predict_proba(X_test)[:, 1]
    final_report = print_evaluation_report(
        f"{best_name}_final_tuned" if not skip_tuning else f"{best_name}_final",
        y_test.values,
        y_pred,
        y_proba,
    )

    roc_path = MODELS_DIR / "roc_curve_best.png"
    plot_roc_curve(
        y_test.values,
        y_proba,
        title=f"ROC — {best_name}",
        save_path=roc_path,
    )

    fi_df = plot_feature_importance(
        best_pipe,
        top_n=25,
        save_path=MODELS_DIR / "feature_importance.png",
    )
    if not fi_df.empty:
        fi_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, BEST_MODEL_PATH)
    logger.info("Saved best pipeline to %s", BEST_MODEL_PATH)

    payload = {
        "comparison": comparison_df.to_dict(orient="records"),
        "best_model": best_name,
        "final_test_metrics": final_report["metrics"],
        "confusion_matrix": final_report["confusion_matrix"],
    }
    save_metrics_json(payload, METRICS_PATH)


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )


def parse_args():
    p = argparse.ArgumentParser(description="Train bank marketing term deposit models.")
    p.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to bank-full.csv (default: data/bank-full.csv)",
    )
    p.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Skip RandomizedSearchCV (faster smoke test).",
    )
    p.add_argument(
        "--tuning-iterations",
        type=int,
        default=25,
        help="RandomizedSearchCV n_iter.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    run_training(
        data_path=args.data,
        skip_tuning=args.skip_tuning,
        tuning_iterations=args.tuning_iterations,
    )


if __name__ == "__main__":
    main()
