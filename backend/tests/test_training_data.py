import numpy as np

from app.services import training
from app.services.training import _best_classification_threshold, chronological_splits
from training.generate_synthetic_dataset import generate_dataset


def test_adaboost_importance_uses_weighted_absolute_coefficients(monkeypatch):
    class Preprocessor:
        def get_feature_names_out(self):
            return np.array(["numeric__cart_value", "categorical__device_phone"])

    class Estimator:
        estimators_ = [
            type("BaseEstimator", (), {"coef_": np.array([[1.0, 0.0]])})(),
            type("BaseEstimator", (), {"coef_": np.array([[3.0, 2.0]])})(),
        ]
        estimator_weights_ = np.array([1.0, 3.0])

    monkeypatch.setattr(
        training,
        "load_model",
        lambda _: ({"estimator": Estimator(), "preprocessor": Preprocessor()}, {}),
    )

    importance = training.global_importance("adaboost")

    assert importance == [
        {"feature": "cart_value", "importance": 0.625},
        {"feature": "device_phone", "importance": 0.375},
    ]


def test_synthetic_dataset_retains_full_customer_disjoint_splits():
    dataset = generate_dataset()

    splits, report = chronological_splits(dataset)

    assert report["customer_overlap_purged"] == 0
    assert report["rows_after_customer_purge"] == {
        "train": 70_000,
        "tuning_validation": 5_000,
        "calibration_validation": 5_000,
        "threshold_validation": 5_000,
        "test": 15_000,
    }
    assert all(split["cart_abandoned"].nunique() == 2 for split in splits.values())


def test_operating_threshold_can_predict_both_classes():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.6, 0.8])

    threshold = _best_classification_threshold(labels, probabilities)

    assert threshold == 0.6
    assert (probabilities >= threshold).tolist() == [False, False, True, True]
