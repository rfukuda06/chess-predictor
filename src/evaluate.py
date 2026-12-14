"""The single scoring function used for every model in this project.

    from evaluate import CLASSES, evaluate
    result = evaluate(y_true, proba)

`y_true` is a sequence of "win" / "draw" / "loss" (the outcome for White) and
`proba` an (n, 3) array of probabilities in the order given by CLASSES.
"""

import numpy as np
import pandas as pd

CLASSES = ["win", "draw", "loss"]  # column order of every probability array

# Probabilities are clipped to [EPS, 1 - EPS] before taking logs so a model
# that assigns exactly 0 to what happened gets a large finite penalty
# (-ln(1e-15) = 34.5) instead of infinity. `n_zero_prob_true` reports how
# often that happened, because even one such game dominates the log loss.
EPS = 1e-15


def evaluate(y_true, proba, n_calibration_bins=10):
    """Score 3-class outcome probabilities.

    Returns a dict with:
      n                 number of games
      log_loss          mean negative log-probability of the true outcome
      accuracy          share of games where the most probable class was right
                        (ties go to the first class in CLASSES order)
      per_class         DataFrame indexed by class: precision, recall,
                        n_true, n_predicted (precision is NaN if never predicted)
      draw_calibration  DataFrame: games grouped by predicted P(draw), with the
                        mean predicted P(draw) and the observed draw rate
      n_zero_prob_true  games whose true outcome was given probability 0
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    assert proba.ndim == 2 and proba.shape == (len(y_true), len(CLASSES)), proba.shape
    assert set(np.unique(y_true)) <= set(CLASSES), np.unique(y_true)
    assert np.isfinite(proba).all(), "probabilities contain NaN/inf"
    assert (proba >= 0).all(), "negative probability"
    assert np.allclose(proba.sum(axis=1), 1, atol=1e-6), "rows must sum to 1"

    y_idx = np.array([CLASSES.index(c) for c in y_true])
    p_true = proba[np.arange(len(y_idx)), y_idx]
    log_loss = float(per_game_log_loss(y_true, proba).mean())

    pred_idx = proba.argmax(axis=1)
    accuracy = float((pred_idx == y_idx).mean())

    rows = []
    for k, name in enumerate(CLASSES):
        n_true = int((y_idx == k).sum())
        n_pred = int((pred_idx == k).sum())
        hits = int(((y_idx == k) & (pred_idx == k)).sum())
        rows.append(
            {
                "class": name,
                "precision": hits / n_pred if n_pred else np.nan,
                "recall": hits / n_true if n_true else np.nan,
                "n_true": n_true,
                "n_predicted": n_pred,
            }
        )
    per_class = pd.DataFrame(rows).set_index("class")

    return {
        "n": len(y_idx),
        "log_loss": log_loss,
        "accuracy": accuracy,
        "per_class": per_class,
        "draw_calibration": draw_calibration(y_idx, proba, n_calibration_bins),
        "n_zero_prob_true": int((p_true == 0).sum()),
    }


def per_game_log_loss(y_true, proba):
    """-log(probability given to what actually happened), one value per game.
    evaluate()'s log_loss is the mean of this; exposed so that differences
    between two models can be bootstrapped game by game."""
    y_idx = np.array([CLASSES.index(c) for c in np.asarray(y_true)])
    p_true = np.asarray(proba, dtype=float)[np.arange(len(y_idx)), y_idx]
    return -np.log(np.clip(p_true, EPS, 1 - EPS))


def draw_calibration(y_idx, proba, n_bins=10):
    """Group games into equal-sized bins of predicted P(draw) and compare the
    mean prediction with how often a draw actually happened. A calibrated
    model has predicted ~= observed in every row."""
    k = CLASSES.index("draw")
    table = pd.DataFrame({"p_draw": proba[:, k], "is_draw": (y_idx == k).astype(float)})
    # Rank-based bins; duplicates="drop" collapses bins when many games share
    # one predicted value (e.g. a constant-prediction baseline -> one row).
    bins = pd.qcut(table["p_draw"], q=n_bins, duplicates="drop")
    if bins.isna().all():  # every prediction identical
        bins = pd.Series("all", index=table.index)
    out = table.groupby(bins, observed=True).agg(
        games=("is_draw", "size"),
        predicted=("p_draw", "mean"),
        observed=("is_draw", "mean"),
    )
    out.index = out.index.astype(str)
    out.index.name = "p_draw_bin"
    out["observed_minus_predicted"] = out["observed"] - out["predicted"]
    return out
