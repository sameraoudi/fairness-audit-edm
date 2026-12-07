"""Baseline models and the three mitigation methods.

Methods
-------
Baseline      XGBoost (OULAD, UCI) or HistGradientBoosting (xAPI).
Reweighing    Kamiran & Calders (2012): w(g, y) = P(g) P(y) / P(g, y), used as
              sample weights when refitting the baseline learner.
Thresholding  fairlearn ThresholdOptimizer (equalized_odds) on the frozen
              baseline, fit on the VALIDATION fold. Predictions are randomised,
              so `random_state` is set per run.
Adversarial   Gradient-reversal network: encoder 2 x 64 ReLU, linear outcome
              head, adversary 64-32-K (K = number of sensitive groups).
              Adam lr=0.001, batch 256, 50 epochs, lambda=0.5 (gradient-
              reversal coefficient); loss = BCE(y) + CE(group) through GRL.
"""
from __future__ import annotations

import random
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

THRESHOLD_CONSTRAINT = "equalized_odds"
ADV_CONFIG = dict(hidden=64, adv_hidden=32, lr=1e-3, batch_size=256, epochs=50, lam=0.5)


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def make_baseline(kind: str, seed: int):
    if kind == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(use_label_encoder=False, eval_metric="logloss",
                             random_state=seed, n_jobs=1)
    if kind == "histgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(random_state=seed)
    raise ValueError(kind)


def reweighing_weights(y, group) -> np.ndarray:
    """Kamiran & Calders reweighing: w = P(g)P(y)/P(g,y)."""
    df = pd.DataFrame({"y": np.asarray(y).astype(int), "g": np.asarray(group).astype(str)})
    n = len(df)
    p_g = df["g"].map(df["g"].value_counts() / n)
    p_y = df["y"].map(df["y"].value_counts() / n)
    p_gy = df.groupby(["g", "y"])["y"].transform("size") / n
    return (p_g * p_y / p_gy).values


# ---------------------------------------------------------------------------
# Threshold optimisation
# ---------------------------------------------------------------------------
def fit_threshold_optimizer(estimator, X_val, y_val, s_val, X_fallback=None,
                            y_fallback=None, s_fallback=None) -> Tuple[object, str]:
    """Fit on the validation fold; if a group is degenerate there (e.g. only one
    outcome class, common in small UCI cells), refit on train+val.

    Returns (optimizer or None, status) with status in
    {"val", "train+val", "failed:<reason>"}.
    """
    from fairlearn.postprocessing import ThresholdOptimizer

    def _fit(X, y, s):
        to = ThresholdOptimizer(estimator=estimator, constraints=THRESHOLD_CONSTRAINT,
                                predict_method="predict_proba", prefit=True)
        to.fit(X, np.asarray(y).astype(int), sensitive_features=np.asarray(s).astype(str))
        return to

    # Only data-degeneracy errors (fairlearn raises ValueError) are handled;
    # anything else (e.g. library incompatibilities) propagates.
    try:
        return _fit(X_val, y_val, s_val), "val"
    except ValueError as e:
        first = str(e).split("\n")[0][:80]
    if X_fallback is not None:
        try:
            return _fit(X_fallback, y_fallback, s_fallback), "train+val"
        except ValueError as e:
            return None, f"failed:{str(e).split(chr(10))[0][:80]}"
    return None, f"failed:{first}"


def threshold_predict(to, X, s, seed: int) -> Tuple[Optional[np.ndarray], str]:
    import warnings
    try:
        with warnings.catch_warnings():
            # fairlearn writes float64 interpolated probabilities into the
            # estimator's float32 array (pandas FutureWarning); the downcast is
            # harmless for a probability used only for randomised thresholding.
            warnings.filterwarnings("ignore", message=".*incompatible with float32.*")
            return to.predict(X, sensitive_features=np.asarray(s).astype(str),
                              random_state=seed).astype(int), "ok"
    except ValueError as e:  # e.g. a group unseen at fit time
        return None, f"failed_predict:{str(e).split(chr(10))[0][:80]}"


# ---------------------------------------------------------------------------
# Adversarial debiasing
# ---------------------------------------------------------------------------
def _set_seeds(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def train_adversarial(X_train: np.ndarray, y_train: np.ndarray, s_train: np.ndarray,
                      seed: int, cfg: Dict = ADV_CONFIG):
    """Train the gradient-reversal network. `s_train` are group labels (any
    hashable); the adversary predicts them as a K-class problem.
    Returns a predict(X) -> (labels, probabilities) callable."""
    import torch
    import torch.nn as nn

    _set_seeds(seed)
    classes = sorted(pd.unique(np.asarray(s_train).astype(str)))
    s_idx = pd.Series(np.asarray(s_train).astype(str)).map({c: i for i, c in enumerate(classes)}).values

    class GRL(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lam):
            ctx.lam = lam
            return x.view_as(x)

        @staticmethod
        def backward(ctx, g):
            return -ctx.lam * g, None

    class FairNet(nn.Module):
        def __init__(self, d_in, k):
            super().__init__()
            h = cfg["hidden"]
            self.encoder = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
            self.classifier = nn.Linear(h, 1)
            self.adversary = nn.Sequential(nn.Linear(h, cfg["adv_hidden"]), nn.ReLU(),
                                           nn.Linear(cfg["adv_hidden"], k))

        def forward(self, x, lam):
            z = self.encoder(x)
            return self.classifier(z), self.adversary(GRL.apply(z, lam))

    Xt = torch.tensor(np.asarray(X_train, dtype=np.float32))
    yt = torch.tensor(np.asarray(y_train, dtype=np.float32)).view(-1, 1)
    st = torch.tensor(s_idx, dtype=torch.long)
    model = FairNet(Xt.shape[1], len(classes))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    bce, ce = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    n = len(Xt)
    model.train()
    for _ in range(cfg["epochs"]):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, cfg["batch_size"]):
            b = perm[i:i + cfg["batch_size"]]
            opt.zero_grad()
            y_logit, s_logit = model(Xt[b], cfg["lam"])
            loss = bce(y_logit, yt[b]) + ce(s_logit, st[b])
            loss.backward()
            opt.step()
    model.eval()

    def predict(X):
        with torch.no_grad():
            logit, _ = model(torch.tensor(np.asarray(X, dtype=np.float32)), 0.0)
            p = torch.sigmoid(logit).numpy().ravel()
        return (p >= 0.5).astype(int), p

    return predict
