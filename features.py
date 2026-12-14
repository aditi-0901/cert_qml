"""Feature pipeline: user-day table -> scaled matrix -> rotation angles.

Rules that keep the experiment honest:

* Every fitted object (imputer, selector, scaler) is fitted on the training
  rows only. The test rows are transformed with those frozen objects.
* The feature order is fixed by ``data_loader.RAW_FEATURES``. Selection keeps
  a stable order too, so a quantum circuit always maps feature k to qubit k.
* Scaling is MinMax to [0, 1] and then a linear map to [0, pi/2] for RY. Two
  re-uploading blocks give a total rotation of at most pi, so a bigger feature
  never folds back onto a smaller one.

Splits
------
``user_split`` groups by user, so no user is in two splits. This is the
primary protocol, because a per-user model can memorise a person.
``random_split`` is the stratified row split, kept for comparison with the
paper's setup, which does not mention a group split.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from data_loader import RAW_FEATURES

MAX_ANGLE = math.pi / 2.0
SelectorKind = Literal["mi", "pca"]


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------
@dataclass
class Split:
    """Row positions for the three parts, plus a short description."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    kind: str
    n_users_train: int = 0
    n_users_test: int = 0

    def summary(self) -> str:
        return (
            f"{self.kind}: train={len(self.train)} val={len(self.val)} test={len(self.test)} "
            f"(users train={self.n_users_train}, test={self.n_users_test})"
        )


def _three_way(
    users: np.ndarray, has_positive: np.ndarray, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Split unique users 70/15/15, stratified by 'user has a malicious day'.

    A plain group split can put every insider in the training part, which
    leaves the test set with no positives and makes F1 meaningless. The
    stratification keeps insiders in all three parts when there are enough.
    If stratification is impossible (too few users or insiders), a plain
    shuffled 70/15/15 split of the users is used instead.

    Returns (val_users, test_users). Every other user is a training user.
    """
    n = len(users)
    if n < 3:
        raise ValueError("Need at least 3 users to make train/val/test splits.")

    has_positive = np.asarray(has_positive, dtype=int)
    idx = np.arange(n)

    try:
        # Work on positions, so each user's flag always stays attached to it.
        _, rest_idx = train_test_split(
            idx, train_size=0.70, stratify=has_positive, random_state=seed
        )
        val_idx, test_idx = train_test_split(
            rest_idx, test_size=0.5, stratify=has_positive[rest_idx], random_state=seed
        )
    except ValueError:
        # A class is too small to stratify: fall back to a plain shuffle.
        perm = np.random.RandomState(seed).permutation(n)
        n_part = max(1, int(round(0.15 * n)))
        val_idx = perm[:n_part]
        test_idx = perm[n_part : 2 * n_part]

    return users[val_idx], users[test_idx]


def user_split(frame: pd.DataFrame, seed: int = 0) -> Split:
    """70/15/15 by user. No user appears in more than one part."""
    users = frame["user_id"].to_numpy()
    unique = np.unique(users)
    # 1 when the user has at least one malicious day.
    positive = pd.Series(frame["label"].to_numpy()).groupby(users).max().reindex(unique).to_numpy()
    val_users, test_users = _three_way(unique, positive.astype(int), seed)
    test_mask = np.isin(users, test_users)
    val_mask = np.isin(users, val_users)
    train_mask = ~(test_mask | val_mask)
    return Split(
        train=np.where(train_mask)[0],
        val=np.where(val_mask)[0],
        test=np.where(test_mask)[0],
        kind=f"user-grouped (seed {seed})",
        n_users_train=int(np.unique(users[train_mask]).size),
        n_users_test=int(np.unique(users[test_mask]).size),
    )


def random_split(frame: pd.DataFrame, seed: int = 0) -> Split:
    """Stratified row split, 70/15/15. Users can appear in two parts."""
    labels = frame["label"].to_numpy()
    index = np.arange(len(frame))
    train_idx, rest_idx = train_test_split(
        index, train_size=0.70, stratify=labels, random_state=seed
    )
    val_idx, test_idx = train_test_split(
        rest_idx, test_size=0.5, stratify=labels[rest_idx], random_state=seed
    )
    users = frame["user_id"].to_numpy()
    return Split(
        train=train_idx,
        val=val_idx,
        test=test_idx,
        kind=f"stratified rows (seed {seed})",
        n_users_train=int(np.unique(users[train_idx]).size),
        n_users_test=int(np.unique(users[test_idx]).size),
    )


# --------------------------------------------------------------------------
# Feature pipeline
# --------------------------------------------------------------------------
@dataclass
class FeaturePipeline:
    """Impute -> select/reduce -> scale. Fitted on the training rows only."""

    n_features: int = 10
    method: SelectorKind = "mi"
    source_columns: Sequence[str] = field(default_factory=lambda: list(RAW_FEATURES))
    imputer: Optional[SimpleImputer] = None
    selector: Optional[object] = None
    scaler: Optional[MinMaxScaler] = None
    selected_: List[str] = field(default_factory=list)
    mi_scores_: Dict[str, float] = field(default_factory=dict)

    def _raw(self, frame: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
        # iloc = position based, so it is correct for any DataFrame index.
        return frame[list(self.source_columns)].iloc[rows].to_numpy(dtype=np.float64)

    def fit(self, frame: pd.DataFrame, rows: np.ndarray, labels: np.ndarray) -> "FeaturePipeline":
        raw = self._raw(frame, rows)
        self.imputer = SimpleImputer(strategy="median").fit(raw)
        filled = self.imputer.transform(raw)

        if self.method == "mi":
            k = min(self.n_features, filled.shape[1])
            scores = mutual_info_classif(filled, labels, random_state=0)
            order = np.argsort(-scores)[:k]
            keep = np.sort(order)  # keep the source order
            self.mi_scores_ = {
                name: float(score) for name, score in zip(self.source_columns, scores)
            }
            self.selector = keep
            chosen = filled[:, keep]
            self.selected_ = [self.source_columns[i] for i in keep]
        else:
            k = min(self.n_features, filled.shape[0], filled.shape[1])
            pca = PCA(n_components=k, random_state=0).fit(filled)
            self.selector = pca
            chosen = pca.transform(filled)
            self.selected_ = [f"pc{i + 1}" for i in range(k)]

        self.scaler = MinMaxScaler().fit(chosen)
        return self

    def transform(self, frame: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
        if self.imputer is None or self.scaler is None or self.selector is None:
            raise RuntimeError("call fit() before transform()")
        filled = self.imputer.transform(self._raw(frame, rows))
        if self.method == "mi":
            chosen = filled[:, np.asarray(self.selector, dtype=int)]
        else:
            chosen = self.selector.transform(filled)  # type: ignore[union-attr]
        scaled = np.clip(self.scaler.transform(chosen), 0.0, 1.0)
        return np.asarray(scaled, dtype=np.float64)

    @staticmethod
    def to_angles(scaled: np.ndarray) -> np.ndarray:
        """[0, 1] -> [0, pi/2] for RY."""
        return np.clip(scaled, 0.0, 1.0) * MAX_ANGLE


@dataclass
class Prepared:
    """Matrices and labels for one run. Angles are ready for the encoder."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    angles_train: np.ndarray
    angles_val: np.ndarray
    angles_test: np.ndarray
    groups_train: np.ndarray
    groups_test: np.ndarray
    pipeline: FeaturePipeline
    split: Split

    @property
    def n_features(self) -> int:
        return int(self.X_train.shape[1])


def prepare(
    frame: pd.DataFrame,
    split: Split,
    n_features: int = 10,
    method: SelectorKind = "mi",
) -> Prepared:
    """Fit the pipeline on train rows and transform all three parts."""
    labels = frame["label"].to_numpy(dtype=np.int64)
    pipeline = FeaturePipeline(n_features=n_features, method=method).fit(
        frame, split.train, labels[split.train]
    )
    X_train = pipeline.transform(frame, split.train)
    X_val = pipeline.transform(frame, split.val)
    X_test = pipeline.transform(frame, split.test)
    users = frame["user_id"].to_numpy()
    return Prepared(
        X_train=X_train, y_train=labels[split.train],
        X_val=X_val, y_val=labels[split.val],
        X_test=X_test, y_test=labels[split.test],
        angles_train=pipeline.to_angles(X_train),
        angles_val=pipeline.to_angles(X_val),
        angles_test=pipeline.to_angles(X_test),
        groups_train=users[split.train], groups_test=users[split.test],
        pipeline=pipeline, split=split,
    )


def describe_pipeline(pipeline: FeaturePipeline) -> str:
    """Short text for the report: which features survived, in which order."""
    parts = ", ".join(f"{name}" for name in pipeline.selected_)
    head = f"{pipeline.method} selection, {len(pipeline.selected_)} features: {parts}"
    if pipeline.mi_scores_:
        top = sorted(pipeline.mi_scores_.items(), key=lambda kv: -kv[1])[:5]
        head += " | top MI: " + ", ".join(f"{k}={v:.3f}" for k, v in top)
    return head