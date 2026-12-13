"""Low-order logistic-regression residual base for SCN-LP.

This mirrors ``my_main.py --residual-base lr``: the SCN decoder predicts a
residual on top of a logistic regression fitted to the co-occurrence/topology
features of the candidate simplex, with the homophily flag appended.

Training and plotting share this module so the base logits used to score a
checkpoint are built from exactly the same feature definition that was used
when the checkpoint was trained.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from data import DATA_DIR
from low_order import CooccurrenceComplex
from utils import to_pos

_EPS = 1e-5


def _label_dict(dataset: str) -> dict[int, int]:
    path = DATA_DIR / dataset / "labels.csv"
    if not path.is_file():
        return {}
    frame = pd.read_csv(path)
    return {
        int(row["id"]): int(row["group_code"])
        for _, row in frame.iterrows()
    }


def _features(
    complex_: CooccurrenceComplex,
    candidates: list[tuple],
    pred_order: int,
    labels: dict[int, int],
) -> np.ndarray:
    size = pred_order + 1
    topology = complex_.features(to_pos(candidates, complex_), size=size)
    homophily = complex_.homophily_flag(candidates, labels)[:, None]
    return np.hstack([topology, homophily])


def build_train_test_features(
    bundle,
    pred_order: int,
    train_candidates: list[tuple],
    test_candidates: list[tuple],
) -> tuple[np.ndarray, np.ndarray]:
    """Features for the training and test candidate universes.

    Train candidates use the ``[min_t, start_t)`` window; test candidates use
    the observed ``[min_t, med_t)`` window, matching ``my_main.py``.
    """
    data = bundle.data
    labels = _label_dict(bundle.name)
    train_complex = CooccurrenceComplex(data, data.min_t, data.start_t)
    observed_complex = CooccurrenceComplex(data, data.min_t, data.med_t)
    return (
        _features(train_complex, train_candidates, pred_order, labels),
        _features(observed_complex, test_candidates, pred_order, labels),
    )


def build_test_features(
    bundle, pred_order: int, candidates: list[tuple]
) -> np.ndarray:
    """Observed-window features for an arbitrary set of test candidates."""
    data = bundle.data
    labels = _label_dict(bundle.name)
    observed_complex = CooccurrenceComplex(data, data.min_t, data.med_t)
    return _features(observed_complex, candidates, pred_order, labels)


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities, _EPS, 1.0 - _EPS)
    return np.log(clipped / (1.0 - clipped)).astype(np.float32)


def fit_lr_base(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    seed: int = 42,
    n_folds: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Fit the LR base and return fit/val/test logits plus serialisable params.

    The fit logits are out-of-fold so the SCN decoder does not train on a base
    that has already seen the same example, exactly as ``my_main.py`` does.
    """
    y_fit = np.asarray(y_fit)
    oof = np.zeros(len(y_fit), dtype=np.float64)
    splitter = StratifiedKFold(
        n_splits=n_folds, shuffle=True, random_state=seed
    )
    for train_indices, oof_indices in splitter.split(X_fit, y_fit):
        fold_scaler = StandardScaler().fit(X_fit[train_indices])
        fold_classifier = LogisticRegression(
            fit_intercept=True,
            solver="liblinear",
            C=1e42,
            max_iter=2000,
        )
        fold_classifier.fit(
            fold_scaler.transform(X_fit[train_indices]),
            y_fit[train_indices],
        )
        oof[oof_indices] = fold_classifier.predict_proba(
            fold_scaler.transform(X_fit[oof_indices])
        )[:, 1]

    scaler = StandardScaler().fit(X_fit)
    classifier = LogisticRegression(
        fit_intercept=True, solver="liblinear", C=1e42, max_iter=2000
    )
    classifier.fit(scaler.transform(X_fit), y_fit)
    val_probabilities = classifier.predict_proba(
        scaler.transform(X_val)
    )[:, 1]
    test_probabilities = classifier.predict_proba(
        scaler.transform(X_test)
    )[:, 1]

    params = {
        "type": "low_order_lr",
        "feature_size": int(X_fit.shape[1]),
        "scaler_mean": scaler.mean_.astype(float).tolist(),
        "scaler_scale": scaler.scale_.astype(float).tolist(),
        "coef": classifier.coef_.ravel().astype(float).tolist(),
        "intercept": float(classifier.intercept_[0]),
        "n_folds": int(n_folds),
        "seed": int(seed),
        "homophily": True,
    }
    return (
        _logit(oof),
        _logit(val_probabilities),
        _logit(test_probabilities),
        params,
    )


def apply_lr_base(params: dict, features: np.ndarray) -> np.ndarray:
    """Apply saved LR parameters to a feature matrix."""
    mean = np.asarray(params["scaler_mean"], dtype=np.float64)
    scale = np.asarray(params["scaler_scale"], dtype=np.float64)
    coef = np.asarray(params["coef"], dtype=np.float64)
    if features.shape[1] != coef.size:
        raise ValueError(
            f"LR base expects {coef.size} features, got {features.shape[1]}."
        )
    return (
        ((features - mean) / scale) @ coef + float(params["intercept"])
    ).astype(np.float32)
