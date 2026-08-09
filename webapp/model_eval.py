"""
Model evaluation metrics for complaint-to-petition matching.

Computes AUC, precision, recall, F1, accuracy, ROC curve data,
and confusion matrix from labeled data and model predictions.

Design doc §14: Model evaluation with visualizations.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, get_output_dir
from .pipeline import FEATURE_COLUMNS, load_model


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute classification metrics.

    Args:
        y_true: Ground truth binary labels (0 or 1).
        y_prob: Predicted probabilities (0 to 1).
        threshold: Decision threshold for binary prediction.

    Returns:
        Dict with keys: auc, precision, recall, f1, accuracy,
        tp, tn, fp, fn, threshold, n_samples, n_positive, n_negative.
    """
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_pred = (y_prob >= threshold).astype(int)
    n_samples = len(y_true)

    if n_samples == 0:
        return {
            "auc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
            "accuracy": 0.0, "tp": 0, "tn": 0, "fp": 0, "fn": 0,
            "threshold": threshold, "n_samples": 0, "n_positive": 0, "n_negative": 0,
        }

    n_pos = int(y_true.sum())
    n_neg = n_samples - n_pos

    # Compute metrics (handle edge cases)
    try:
        auc = float(roc_auc_score(y_true, y_prob)) if n_pos > 0 and n_neg > 0 else 0.0
    except ValueError:
        auc = 0.0

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))

    # Confusion matrix values
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    return {
        "auc": round(auc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "threshold": threshold,
        "n_samples": n_samples,
        "n_positive": n_pos,
        "n_negative": n_neg,
    }


def compute_roc_data(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_points: int = 100,
) -> dict[str, list[float]]:
    """Compute ROC curve data points for frontend visualization.

    Args:
        y_true: Ground truth binary labels.
        y_prob: Predicted probabilities.
        n_points: Number of data points for the ROC curve.

    Returns:
        Dict with keys: fpr (list[float]), tpr (list[float]),
        thresholds (list[float]).
    """
    from sklearn.metrics import roc_curve

    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0], "thresholds": [1.0, 0.0]}

    fpr, tpr, thresholds = roc_curve(y_true, y_prob)

    # Downsample to n_points for frontend
    if len(fpr) > n_points:
        indices = np.linspace(0, len(fpr) - 1, n_points, dtype=int)
        fpr = fpr[indices]
        tpr = tpr[indices]
        thresholds = thresholds[indices]

    return {
        "fpr": [round(float(x), 4) for x in fpr],
        "tpr": [round(float(x), 4) for x in tpr],
        "thresholds": [round(float(x), 4) for x in thresholds],
    }


def compute_confusion_matrix_data(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute confusion matrix data for frontend visualization.

    Returns:
        Dict with keys: matrix (2x2 list), labels.
    """
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    return {
        "matrix": [[tn, fp], [fn, tp]],
        "labels": {
            "x": ["预测不匹配", "预测匹配"],
            "y": ["实际不匹配", "实际匹配"],
        },
        "counts": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def compute_cross_validation(
    features: np.ndarray,
    labels: np.ndarray,
    n_folds: int = 5,
) -> dict[str, Any]:
    """Compute cross-validation metrics.

    Args:
        features: Feature matrix (n_samples × 3).
        labels: Binary labels.
        n_folds: Number of CV folds.

    Returns:
        Dict with keys: auc_mean, auc_std, auc_scores, precision_mean, etc.
    """
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

    try:
        import xgboost as xgb

        n_neg = int((labels == 0).sum())
        n_pos = int((labels == 1).sum())
        scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

        model = xgb.XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss", random_state=42,
        )
    except ImportError:
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)

    cv = StratifiedKFold(n_splits=min(n_folds, max(2, min(n_pos, n_neg))), shuffle=True, random_state=42)

    scoring = {
        "auc": "roc_auc",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
    }

    results: dict[str, Any] = {}
    for name, scorer in scoring.items():
        try:
            scores = cross_val_score(model, features, labels, cv=cv, scoring=scorer)
            results[name] = [round(float(s), 4) for s in scores]
            results[f"{name}_mean"] = round(float(np.mean(scores)), 4)
            results[f"{name}_std"] = round(float(np.std(scores)), 4)
        except Exception:
            results[name] = []
            results[f"{name}_mean"] = 0.0
            results[f"{name}_std"] = 0.0

    return results


def get_feature_importance(model: Any) -> dict[str, float] | None:
    """Extract feature importance from a trained model.

    Supports XGBoost, LogisticRegression, and any sklearn-compatible model
    with feature_importances_ or coef_ attributes.

    Returns:
        Dict mapping feature name to importance (float), or None.
    """
    try:
        if hasattr(model, "feature_importances_"):
            return {
                FEATURE_COLUMNS[i]: round(float(v), 4)
                for i, v in enumerate(model.feature_importances_)
            }
        elif hasattr(model, "coef_"):
            coef = model.coef_
            if coef.ndim > 1:
                coef = coef[0]
            # Normalize absolute values for comparability
            abs_coef = np.abs(coef)
            total = abs_coef.sum()
            if total > 0:
                return {
                    FEATURE_COLUMNS[i]: round(float(abs_coef[i] / total), 4)
                    for i in range(len(coef))
                }
            return {FEATURE_COLUMNS[i]: round(float(v), 4) for i, v in enumerate(coef)}
    except Exception:
        pass
    return None


def evaluate_model(task_id: int) -> dict[str, Any]:
    """Evaluate a task's model using its labeled data.

    Loads the feature matrix with labels, predicts with the task model,
    and returns all evaluation metrics plus visualization data.

    Returns:
        Dict with keys: metrics, roc_data, confusion_matrix, cv_results,
        feature_importance.
    """
    output_dir = get_output_dir(task_id)
    feature_path = output_dir / "feature_matrix.csv"

    if not feature_path.exists():
        return {"error": "no feature matrix found; run recall + feature extraction first"}

    features_df = pd.read_csv(feature_path)
    labeled = features_df[features_df["label"].notna()].copy()

    if labeled.empty:
        return {"error": "no labeled data in feature matrix; upload labels dataset"}

    if labeled["label"].nunique() < 2:
        return {
            "error": "labeled data must contain both positive (1) and negative (0) samples",
            "n_samples": int(len(labeled)),
            "n_positive": int(labeled["label"].sum()),
            "n_negative": int((labeled["label"] == 0).sum()),
        }

    y_true = labeled["label"].astype(int).values
    X = labeled[FEATURE_COLUMNS].values

    model, config = load_model(task_id)
    threshold = float(config.get("threshold", 0.5))

    # Predict
    try:
        y_prob = np.array([float(v[1]) for v in model.predict_proba(X)])
    except Exception:
        # Fallback for models without predict_proba
        y_prob = model.predict(X).astype(float)

    # Metrics
    metrics = compute_metrics(y_true, y_prob, threshold)

    # ROC curve
    roc_data = compute_roc_data(y_true, y_prob)

    # Confusion matrix
    y_pred = (y_prob >= threshold).astype(int)
    cm_data = compute_confusion_matrix_data(y_true, y_pred)

    # Cross-validation
    cv_results = compute_cross_validation(X, y_true)

    # Feature importance
    feature_importance = get_feature_importance(model)

    return {
        "metrics": metrics,
        "roc_data": roc_data,
        "confusion_matrix": cm_data,
        "cv_results": cv_results,
        "feature_importance": feature_importance,
        "model_algorithm": config.get("algorithm", "unknown"),
        "feature_columns": FEATURE_COLUMNS,
    }
