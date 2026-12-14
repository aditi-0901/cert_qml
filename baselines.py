"""Classical baselines on the same features, splits and seeds.

Every estimator is a scikit-learn pipeline that scales on the training fold
inside ``GridSearchCV``, so no scaler ever sees a test row.

Handling of the rare class
--------------------------
* ``none``          -- plain fit.
* ``class_weight``  -- ``class_weight="balanced"`` for SVM, logistic
                       regression, decision tree and random forest;
                       ``scale_pos_weight`` for XGBoost; a positive weight in
                       the loss for the 1D-CNN. KNN and the scikit-learn MLP
                       have no class weighting, so for them this strategy is
                       identical to ``none`` (see ``ModelSpec.weighted``).
* ``smote``         -- SMOTE applied to the training fold only, inside the
                       cross-validation pipeline, so a validation fold is
                       never synthesised.

XGBoost and the 1D-CNN are optional: if the package is missing, the model is
reported as "not run" instead of being replaced by a different one.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:  # optional
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline

    HAVE_IMBLEARN = True
except Exception:  # pragma: no cover
    HAVE_IMBLEARN = False

try:  # optional
    from xgboost import XGBClassifier

    HAVE_XGBOOST = True
except Exception:  # pragma: no cover
    HAVE_XGBOOST = False

try:  # optional
    import torch
    import torch.nn as nn

    HAVE_TORCH = True
except Exception:  # pragma: no cover
    HAVE_TORCH = False


# --------------------------------------------------------------------------
# 1D CNN over the feature vector, in PyTorch
# --------------------------------------------------------------------------
if HAVE_TORCH:

    class CNN1D(nn.Module):
        """Two convolution blocks over the 1-D feature vector, then a head.

        The input is one channel of length n_features, so the kernel slides
        across neighbouring features. That is the closest 1-D analogue of the
        image CNN used in the insider-threat papers.
        """

        def __init__(self, n_features: int, channels: int = 16) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(1, channels, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(channels, channels * 2, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(channels * 2, 1),
            )

        def forward(self, x):  # noqa: D401 - torch signature
            return self.net(x.unsqueeze(1)).squeeze(-1)

    class TorchCNN(ClassifierMixin, BaseEstimator):
        """sklearn-compatible wrapper so GridSearchCV can tune the CNN.

        ``balance=True`` weights the rare class in the loss. It is switched on
        only for the ``class_weight`` strategy, so SMOTE is never combined
        with a second form of balancing.
        """

        def __init__(
            self, n_features: int = 10, epochs: int = 30, lr: float = 0.01,
            channels: int = 16, seed: int = 0, batch_size: int = 128,
            balance: bool = False,
        ) -> None:
            self.n_features = n_features
            self.epochs = epochs
            self.lr = lr
            self.channels = channels
            self.seed = seed
            self.batch_size = batch_size
            self.balance = balance

        def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchCNN":
            torch.set_num_threads(1)  # small tensors: extra threads only add cost
            torch.manual_seed(self.seed)
            self.model_ = CNN1D(self.n_features, self.channels)
            self.scaler_ = StandardScaler().fit(X)
            Xs = torch.tensor(self.scaler_.transform(X), dtype=torch.float32)
            ys = torch.tensor(np.asarray(y, dtype=np.float32))

            if self.balance:
                positive = float(np.clip(ys.mean(), 1e-6, 1 - 1e-6))
                criterion = nn.BCEWithLogitsLoss(
                    pos_weight=torch.tensor((1.0 - positive) / positive)
                )
            else:
                criterion = nn.BCEWithLogitsLoss()

            optimiser = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
            self.classes_ = np.array([0, 1])
            dataset = torch.utils.data.TensorDataset(Xs, ys)
            generator = torch.Generator().manual_seed(self.seed)
            loader = torch.utils.data.DataLoader(
                dataset, batch_size=self.batch_size, shuffle=True, generator=generator
            )
            self.model_.train()
            for _ in range(self.epochs):
                for xb, yb in loader:
                    optimiser.zero_grad()
                    loss = criterion(self.model_(xb), yb)
                    loss.backward()
                    optimiser.step()
            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            self.model_.eval()
            with torch.no_grad():
                logits = self.model_(
                    torch.tensor(self.scaler_.transform(X), dtype=torch.float32)
                )
                p = torch.sigmoid(logits).numpy()
            return np.column_stack([1.0 - p, p])

        def predict(self, X: np.ndarray) -> np.ndarray:
            return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# --------------------------------------------------------------------------
# Model zoo
# --------------------------------------------------------------------------
@dataclass
class ModelSpec:
    """One baseline: name, factory, small tuning grid, notes for the table.

    ``weighted`` is False for models that cannot use class weighting; for
    them the ``class_weight`` strategy is the same as ``none``.
    """

    name: str
    factory: Callable[[str], object]
    grid: Dict[str, List[object]]
    strategy: str
    note: str = ""
    weighted: bool = True


def _svc(kernel: str) -> Callable[[str], object]:
    """SVM factory. ``probability=True`` so ROC/PR curves can be drawn."""

    def build(imbalance: str):
        weight = "balanced" if imbalance == "class_weight" else None
        return make_pipeline(
            StandardScaler(), SVC(kernel=kernel, class_weight=weight, probability=True, random_state=0)
        )

    return build


def model_zoo(n_features: int) -> List[ModelSpec]:
    """All baselines. ``n_features`` is needed by the CNN input layer."""
    specs: List[ModelSpec] = []

    specs.append(
        ModelSpec(
            "SVM (RBF)",
            _svc("rbf"),
            {"model__C": [1.0, 3.0, 10.0]},
            "kernel margin",
            "kernel SVM on the scaled features",
        )
    )
    specs.append(
        ModelSpec(
            "SVM (linear)",
            _svc("linear"),
            {"model__C": [0.1, 0.5, 1.0]},
            "linear margin",
            "linear SVM",
        )
    )
    specs.append(
        ModelSpec(
            "Logistic regression",
            lambda imbalance: make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced" if imbalance == "class_weight" else None,
                ),
            ),
            {"model__C": [0.5, 2.0]},
            "linear, log-loss",
            "strong baseline on tabular data",
        )
    )
    specs.append(
        ModelSpec(
            "Decision tree",
            lambda imbalance: DecisionTreeClassifier(
                max_depth=6, class_weight="balanced" if imbalance == "class_weight" else None,
                random_state=0,
            ),
            {"max_depth": [4, 6]},
            "rule tree",
            "single tree, depth capped",
        )
    )
    specs.append(
        ModelSpec(
            "KNN",
            lambda imbalance: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
            {"model__n_neighbors": [3, 5, 9]},
            "instance based",
            "k tuned over 3, 5, 9; no class weighting; slow at inference",
            weighted=False,
        )
    )
    specs.append(
        ModelSpec(
            "Random forest",
            lambda imbalance: RandomForestClassifier(
                n_estimators=250,
                class_weight="balanced_subsample" if imbalance == "class_weight" else None,
                random_state=0,
                n_jobs=-1,
            ),
            {"n_estimators": [250], "max_depth": [None, 12]},
            "bagged trees",
            "the paper's 2022 baseline [37]",
        )
    )
    if HAVE_XGBOOST:
        specs.append(
            ModelSpec(
                "XGBoost",
                lambda imbalance: XGBClassifier(
                    n_estimators=250,
                    learning_rate=0.1,
                    max_depth=4,
                    subsample=0.9,
                    eval_metric="logloss",
                    random_state=0,
                    n_jobs=2,
                    scale_pos_weight=1.0,
                ),
                {"n_estimators": [250], "max_depth": [3, 4]},
                "boosted trees",
                "the paper's 2020 baseline [33]",
            )
        )
    specs.append(
        ModelSpec(
            "MLP (feed-forward)",
            lambda imbalance: make_pipeline(
                StandardScaler(),
                MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=800, random_state=0),
            ),
            {"model__hidden_layer_sizes": [(64, 32)], "model__alpha": [1e-4, 1e-3]},
            "feed-forward net",
            "same family as the paper's QNN comparison [38]; no class weighting",
            weighted=False,
        )
    )
    if HAVE_TORCH:
        specs.append(
            ModelSpec(
                "1D-CNN",
                lambda imbalance: TorchCNN(
                    n_features=n_features, seed=0, balance=(imbalance == "class_weight")
                ),
                {"epochs": [30]},
                "convolution over features",
                "1-D CNN, PyTorch",
            )
        )
    return specs


def make_pipeline_for(spec: ModelSpec, imbalance: str) -> object:
    """Estimator for one imbalance strategy. SMOTE stays inside the pipeline."""
    if imbalance == "smote":
        if not HAVE_IMBLEARN:
            raise RuntimeError("SMOTE requested but imbalanced-learn is not installed")
        base = spec.factory("none")
        return ImbPipeline([("smote", SMOTE(random_state=0)), ("model", base)])
    return spec.factory(imbalance)


def _prefix_grid(estimator: object, grid: Dict[str, List[object]]) -> Dict[str, List[object]]:
    """Map bare parameter names to pipeline names, through nested pipelines.

    A SMOTE pipeline holds another pipeline, so the name can need two prefixes:
    ``model__svc__C``. This walks the steps from the outside in.
    """
    steps = getattr(estimator, "steps", None)
    if steps:
        last_name, last = steps[-1]
        inner = _prefix_grid(last, grid)
        return {f"{last_name}__{key}": values for key, values in inner.items()}
    return {key.split("__")[-1]: values for key, values in grid.items()}


def _find_estimator(estimator: object) -> object:
    """Return the model at the end of a (possibly imblearn) pipeline."""
    steps = getattr(estimator, "steps", None)
    return steps[-1][1] if steps else estimator


def fit_baseline(
    spec: ModelSpec,
    imbalance: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 0,
    cv_folds: int = 3,
) -> Tuple[object, Dict[str, object], float, float]:
    """Tune on the training rows, refit on all of them.

    Returns (model, best_params, seconds_to_fit, 0.0). The last value is a
    placeholder kept for compatibility; seconds per sample are measured by
    ``predict_with_timing``.
    """
    y_train = np.asarray(y_train)
    smallest_class = int(np.bincount(y_train.astype(int), minlength=2).min())
    folds_used = min(cv_folds, smallest_class)
    if folds_used < 2:
        raise ValueError(
            f"Training data has only {smallest_class} row(s) in the rarer class; "
            "need at least 2 to cross-validate."
        )

    estimator = make_pipeline_for(spec, imbalance)
    grid = _prefix_grid(estimator, spec.grid)

    if HAVE_XGBOOST and imbalance == "class_weight":
        positives = max(int(y_train.sum()), 1)
        core = _find_estimator(estimator)
        if isinstance(core, XGBClassifier):
            core.set_params(scale_pos_weight=(len(y_train) - positives) / positives)

    folds = StratifiedKFold(n_splits=folds_used, shuffle=True, random_state=seed)
    scoring = "average_precision"  # PR-AUC: the honest choice for a rare class
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search = GridSearchCV(estimator, grid, cv=folds, scoring=scoring, n_jobs=1, refit=True)
        started = time.perf_counter()
        search.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - started
    model = search.best_estimator_
    return model, dict(search.best_params_), fit_seconds, 0.0


def predict_with_timing(model: object, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return (labels, score for class 1, seconds per sample)."""
    started = time.perf_counter()
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X))[:, 1]
    else:  # e.g. SVC without probability is not used here
        proba = np.asarray(model.decision_function(X))
        proba = 1.0 / (1.0 + np.exp(-proba))
    labels = (proba >= 0.5).astype(int)
    elapsed = time.perf_counter() - started
    return labels, proba, elapsed / max(len(X), 1)


AVAILABILITY = {
    "xgboost": HAVE_XGBOOST,
    "torch (1D-CNN)": HAVE_TORCH,
    "imbalanced-learn (SMOTE)": HAVE_IMBLEARN,
}