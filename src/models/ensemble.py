"""
Soft-vote ensemble: TF-IDF SVM + Random Forest + XGBoost.
Calibrated probabilities using isotonic regression.
"""

from __future__ import annotations

import numpy as np
import joblib
from pathlib import Path
from typing import Any

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier


def _select_text(X):
    return X["verbatim_clean"]


def _select_numeric(X):
    numeric_cols = ["nps_score", "verbatim_length", "word_count",
                    "has_exclamation", "has_question", "is_short",
                    "account_tenure_months", "previous_contacts_30d"]
    return X[numeric_cols].values


def build_tfidf_svm(cfg: dict) -> Pipeline:
    svm_cfg = cfg.get("svm", {})
    vectorizer = TfidfVectorizer(
        max_features=cfg.get("max_features_tfidf", 25000),
        ngram_range=tuple(cfg.get("ngram_range", [1, 3])),
        sublinear_tf=True,
        min_df=2,
        analyzer="word",
    )
    base_svm = SGDClassifier(
        loss="modified_huber",
        C=svm_cfg.get("C", 1.5),
        class_weight=svm_cfg.get("class_weight", "balanced"),
        max_iter=1000,
        random_state=42,
    )
    calibrated_svm = CalibratedClassifierCV(base_svm, method="isotonic", cv=5)
    return Pipeline([
        ("text_selector", FunctionTransformer(_select_text)),
        ("tfidf", vectorizer),
        ("svm", calibrated_svm),
    ])


def build_random_forest(cfg: dict) -> Pipeline:
    rf_cfg = cfg.get("random_forest", {})
    feature_union = FeatureUnion([
        ("text", Pipeline([
            ("select", FunctionTransformer(_select_text)),
            ("tfidf", TfidfVectorizer(max_features=10000, sublinear_tf=True)),
        ])),
        ("numeric", FunctionTransformer(_select_numeric)),
    ])
    rf = RandomForestClassifier(
        n_estimators=rf_cfg.get("n_estimators", 400),
        max_depth=rf_cfg.get("max_depth", 20),
        min_samples_leaf=rf_cfg.get("min_samples_leaf", 3),
        class_weight=rf_cfg.get("class_weight", "balanced_subsample"),
        n_jobs=-1,
        random_state=42,
    )
    return Pipeline([("features", feature_union), ("rf", rf)])


def build_xgboost(cfg: dict) -> Pipeline:
    xgb_cfg = cfg.get("xgboost", {})
    feature_union = FeatureUnion([
        ("text", Pipeline([
            ("select", FunctionTransformer(_select_text)),
            ("tfidf", TfidfVectorizer(max_features=8000, sublinear_tf=True)),
        ])),
        ("numeric", FunctionTransformer(_select_numeric)),
    ])
    xgb = XGBClassifier(
        n_estimators=xgb_cfg.get("n_estimators", 500),
        max_depth=xgb_cfg.get("max_depth", 6),
        learning_rate=xgb_cfg.get("learning_rate", 0.05),
        subsample=xgb_cfg.get("subsample", 0.85),
        scale_pos_weight=xgb_cfg.get("scale_pos_weight", 2.3),
        eval_metric="auc",
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("features", feature_union), ("xgb", xgb)])


class DetectorEnsemble:
    """Soft-vote ensemble combining three complementary classifiers."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._ensemble: VotingClassifier | None = None
        self.threshold: float = cfg.get("scoring", {}).get("threshold_detractor", 0.45)

    def build(self) -> DetectorEnsemble:
        svm = build_tfidf_svm(self.cfg)
        rf = build_random_forest(self.cfg)
        xgb = build_xgboost(self.cfg)
        self._ensemble = VotingClassifier(
            estimators=[("svm", svm), ("rf", rf), ("xgb", xgb)],
            voting="soft",
            weights=[1, 1.2, 1.2],
        )
        return self

    def fit(self, X, y) -> DetectorEnsemble:
        assert self._ensemble is not None, "Call .build() before .fit()"
        self._ensemble.fit(X, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self._ensemble.predict_proba(X)

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)[:, 1]
        return (proba >= self.threshold).astype(int)

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> DetectorEnsemble:
        return joblib.load(path)
