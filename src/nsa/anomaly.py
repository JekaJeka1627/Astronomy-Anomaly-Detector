
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import IsolationForest

FEATURES = ["v_mean","v_var","a_mean","a_var","turn_rate_var","luma_var","length"]

@dataclass
class IFModel:
    model: IsolationForest

    @classmethod
    def train_from_normal(cls, feats: list[dict]):
        X = np.array([[f[k] for k in FEATURES] for f in feats if all(k in f for k in FEATURES)], dtype=float)
        model = IsolationForest(n_estimators=200, contamination=0.02, random_state=42)
        model.fit(X)
        return cls(model)

    def score(self, feats: list[dict]) -> np.ndarray:
        X = np.array([[f[k] for k in FEATURES] for f in feats if all(k in f for k in FEATURES)], dtype=float)
        raw = self.model.score_samples(X)
        return -raw  # higher = more anomalous
