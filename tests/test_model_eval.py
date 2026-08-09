"""Tests for model_eval module."""
import pytest
import numpy as np
from webapp.model_eval import (
    compute_metrics,
    compute_roc_data,
    compute_confusion_matrix_data,
    compute_cross_validation,
    get_feature_importance,
)


class TestComputeMetrics:
    def test_perfect_prediction(self):
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.9, 0.95])
        m = compute_metrics(y_true, y_prob)
        assert m["auc"] == 1.0
        assert m["precision"] == 1.0
        assert m["recall"] == 1.0
        assert m["f1"] == 1.0

    def test_mixed_prediction(self):
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        y_prob = np.array([0.1, 0.3, 0.7, 0.9, 0.2, 0.8, 0.15, 0.85])
        m = compute_metrics(y_true, y_prob)
        assert m["auc"] >= 0.9
        assert m["n_samples"] == 8
        assert m["n_positive"] == 4
        assert m["n_negative"] == 4

    def test_empty_input(self):
        m = compute_metrics(np.array([]), np.array([]))
        assert m["n_samples"] == 0
        assert m["auc"] == 0.0

    def test_all_positive(self):
        y_true = np.array([1, 1, 1, 1])
        y_prob = np.array([0.9, 0.8, 0.7, 0.6])
        m = compute_metrics(y_true, y_prob)
        assert m["n_positive"] == 4
        assert m["n_negative"] == 0


class TestROC:
    def test_roc_data(self):
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        y_prob = np.array([0.1, 0.3, 0.7, 0.9, 0.2, 0.8, 0.15, 0.85])
        roc = compute_roc_data(y_true, y_prob)
        assert "fpr" in roc
        assert "tpr" in roc
        assert len(roc["fpr"]) > 0
        assert all(0 <= x <= 1 for x in roc["fpr"])
        assert all(0 <= x <= 1 for x in roc["tpr"])

    def test_roc_single_class(self):
        y_true = np.array([1, 1, 1])
        y_prob = np.array([0.9, 0.8, 0.7])
        roc = compute_roc_data(y_true, y_prob)
        assert len(roc["fpr"]) == 2  # fallback diagonal


class TestConfusionMatrix:
    def test_cm_data(self):
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1, 0, 0])
        cm = compute_confusion_matrix_data(y_true, y_pred)
        assert cm["counts"]["tn"] == 2
        assert cm["counts"]["fp"] == 1
        assert cm["counts"]["fn"] == 1
        assert cm["counts"]["tp"] == 2


class TestCrossValidation:
    def test_cv_computation(self):
        X = np.random.rand(20, 3)
        y = np.array([0] * 10 + [1] * 10)
        cv = compute_cross_validation(X, y, n_folds=3)
        assert "auc_mean" in cv
        assert "f1_mean" in cv


class TestFeatureImportance:
    def test_xgboost_importances(self):
        try:
            import xgboost as xgb
            model = xgb.XGBClassifier(n_estimators=10, max_depth=2, random_state=42)
            X = np.random.rand(10, 3)
            y = np.array([0, 1] * 5)
            model.fit(X, y)
            imp = get_feature_importance(model)
            assert imp is not None
            assert "entity_similarity" in imp
        except ImportError:
            pytest.skip("xgboost not installed")
