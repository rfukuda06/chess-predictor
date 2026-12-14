"""Baselines: fit on train only, report on val only. The test split is not touched.

Usage:
    python3 src/prepare_data.py   # once; writes data/prepared.csv
    python3 src/baselines.py

Baselines
  a. Class priors      training win/draw/loss shares for every game
  b. Higher rated wins White if white_pre >= black_pre, else Black (accuracy only)
  c. Elo + draw rate   E = 1 / (1 + 10^(-(white_pre - black_pre + w) / s))
                       D = training draw rate for the game's |rating gap| bin,
                           clipped to at most 2 * min(E, 1 - E)
                       P(draw) = D, P(win) = E - D/2, P(loss) = 1 - E - D/2
                       then every class floored at PROB_FLOOR and renormalised
                       reported with fixed s=400, w=0 and with s, w fitted on train

Games with a missing pre-game rating are excluded from fitting but kept in
val, where they are given the class priors, so no game is dropped from the
evaluation.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import CLASSES, evaluate

ROOT = Path(__file__).resolve().parent.parent
PREPARED_CSV = ROOT / "data" / "prepared.csv"

GAP_BIN_WIDTH = 25  # rating points; the starting width before merging
MIN_BIN_GAMES = 300  # merge |gap| bins until each has at least this many training games

# No outcome is ever given less than this probability by the Elo baseline.
# Without it the draw clip can set the underdog's win probability to exactly
# 0, and one such upset costs -ln(1e-15) = 34.5 in log loss. 0.5% is a round,
# deliberately small number chosen up front (not tuned on val): even at the
# largest rating gaps, underdogs in the training data win more often than
# this, and a 1-in-200 miss costs a bounded -ln(0.005) = 5.3.
PROB_FLOOR = 0.005


# ---------------------------------------------------------------- baselines


def class_priors(train):
    return train["outcome"].value_counts(normalize=True).reindex(CLASSES).to_numpy()


def predict_priors(df, priors):
    return np.tile(priors, (len(df), 1))


def predict_higher_rated(df, priors):
    """Hard prediction: probability 1 on the higher-rated player (White on a tie)."""
    proba = np.zeros((len(df), 3))
    white = (df["white_rating_pre"] >= df["black_rating_pre"]).to_numpy()
    proba[white, CLASSES.index("win")] = 1
    proba[~white, CLASSES.index("loss")] = 1
    proba[~has_ratings(df).to_numpy()] = priors
    return proba


def has_ratings(df):
    return df["white_rating_pre"].notna() & df["black_rating_pre"].notna()


def rating_diff(df):
    return (df["white_rating_pre"] - df["black_rating_pre"]).astype(float).to_numpy()


def expected_score(diff, s, w):
    return 1 / (1 + 10 ** (-(diff + w) / s))


def fit_elo(train):
    """Fit s (scale) and w (White's advantage, in rating points) on train.

    E is White's expected score, so the target is the actual score: 1 for a
    win, 0.5 for a draw, 0 for a loss. We minimise the cross-entropy between
    score and E. With a = ln(10)/s and b = w*ln(10)/s, E = sigmoid(a*diff + b),
    i.e. a two-parameter logistic regression, solved here by Newton's method.
    """
    fit = train[has_ratings(train)]
    x = rating_diff(fit) / 400  # scaled for numerical conditioning
    score = fit["outcome"].map({"win": 1.0, "draw": 0.5, "loss": 0.0}).to_numpy()
    slope, intercept = 0.0, 0.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-(slope * x + intercept)))
        v = p * (1 - p)
        grad = np.array([np.sum((p - score) * x), np.sum(p - score)])
        hess = np.array([[np.sum(v * x * x), np.sum(v * x)], [np.sum(v * x), np.sum(v)]])
        step = np.linalg.solve(hess, grad)
        slope, intercept = slope - step[0], intercept - step[1]
        if np.abs(step).max() < 1e-10:
            break
    beta = (slope, intercept)
    a, b = beta[0] / 400, beta[1]
    return np.log(10) / a, b / a  # s, w


def fit_draw_table(train):
    """Training draw rate by |rating gap| bin.

    Starts from bins GAP_BIN_WIDTH wide and merges neighbours, smallest gap
    first, until every bin holds at least MIN_BIN_GAMES training games; a
    too-small remainder at the top is merged into the bin below it.
    Returns a DataFrame with columns lo, hi (lo <= |gap| < hi), games, draws, draw_rate.
    """
    fit = train[has_ratings(train)]
    gap = np.abs(rating_diff(fit))
    is_draw = (fit["outcome"] == "draw").to_numpy()
    fine = (gap // GAP_BIN_WIDTH).astype(int)
    games = np.bincount(fine)
    draws = np.bincount(fine, weights=is_draw)

    bins, lo, n, d = [], 0, 0, 0.0
    for i in range(len(games)):
        n += games[i]
        d += draws[i]
        if n >= MIN_BIN_GAMES:
            bins.append([lo * GAP_BIN_WIDTH, (i + 1) * GAP_BIN_WIDTH, n, d])
            lo, n, d = i + 1, 0, 0.0
    if n:  # leftover at the top: fold into the last full bin
        bins[-1][2] += n
        bins[-1][3] += d
    bins[-1][1] = np.inf  # the top bin is open-ended

    table = pd.DataFrame(bins, columns=["lo", "hi", "games", "draws"])
    table["games"] = table["games"].astype(int)
    table["draws"] = table["draws"].astype(int)
    table["draw_rate"] = table["draws"] / table["games"]
    return table


def predict_elo(df, s, w, draw_table, priors):
    """Returns (proba, number of games where the draw-rate clip was binding)."""
    proba = predict_priors(df, priors)
    ok = has_ratings(df).to_numpy()
    diff = rating_diff(df[ok])

    E = expected_score(diff, s, w)
    bin_idx = np.searchsorted(draw_table["hi"].to_numpy(), np.abs(diff), side="right")
    D_table = draw_table["draw_rate"].to_numpy()[bin_idx]
    D = np.minimum(D_table, 2 * np.minimum(E, 1 - E))  # keeps P(win), P(loss) >= 0

    p = np.column_stack([E - D / 2, D, 1 - E - D / 2])  # CLASSES order: win, draw, loss
    p = np.maximum(p, PROB_FLOOR)  # floor every class, then renormalise to sum to 1
    proba[ok] = p / p.sum(axis=1, keepdims=True)
    return proba, int((D < D_table).sum())


# ------------------------------------------------------------------- report


def main():
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    df = pd.read_csv(PREPARED_CSV)
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    # The test split is deliberately never loaded into a model or scored here.

    priors = class_priors(train)
    s_fit, w_fit = fit_elo(train)
    draw_table = fit_draw_table(train)

    n_fit = int(has_ratings(train).sum())
    print(f"train: {len(train)} games ({n_fit} with both pre-game ratings, used for fitting)")
    print(f"val:   {len(val)} games ({int((~has_ratings(val)).sum())} without a pre-game rating -> class priors)")

    elo_fixed, clipped_fixed = predict_elo(val, 400, 0, draw_table, priors)
    elo_fit, clipped_fit = predict_elo(val, s_fit, w_fit, draw_table, priors)
    models = {
        "a. class priors": predict_priors(val, priors),
        "b. higher rated wins": predict_higher_rated(val, priors),
        "c. Elo s=400, w=0": elo_fixed,
        f"c. Elo fitted s={s_fit:.0f}, w={w_fit:.0f}": elo_fit,
    }
    results = {name: evaluate(val["outcome"], proba) for name, proba in models.items()}

    rows = []
    for name, r in results.items():
        pc = r["per_class"]
        row = {"baseline": name, "log_loss": r["log_loss"], "accuracy": r["accuracy"]}
        for c in CLASSES:
            row[f"prec_{c}"] = pc.loc[c, "precision"]
            row[f"rec_{c}"] = pc.loc[c, "recall"]
        row["zero_prob_true"] = r["n_zero_prob_true"]
        rows.append(row)
    table = pd.DataFrame(rows).set_index("baseline")
    # (b) is a hard 0/1 prediction, so log loss is not meaningful for it.
    table.loc["b. higher rated wins", "log_loss"] = np.nan

    print(f"\n=== Baselines on val ({len(val)} games); fitted on train only ===")
    print(table.round(4).to_string(na_rep="-"))
    print("zero_prob_true = val games whose actual outcome was given probability 0")

    print("\n=== Class priors (training shares) ===")
    print(pd.Series(priors, index=CLASSES).round(4).to_string())

    print("\n=== Elo parameters ===")
    print("fixed : s = 400.0, w = 0.0")
    print(f"fitted: s = {s_fit:.1f}, w = {w_fit:.1f}   (w = White's advantage in rating points)")

    print(f"\n=== Training draw rate by |rating gap| (bins merged to >= {MIN_BIN_GAMES} games) ===")
    shown = draw_table.assign(
        gap=[f"{int(lo)}-{int(hi) - 1}" if np.isfinite(hi) else f"{int(lo)}+" for lo, hi in zip(draw_table["lo"], draw_table["hi"])]
    ).set_index("gap")[["games", "draws", "draw_rate"]]
    print(shown.round(4).to_string())
    print(f"total: {shown['games'].sum()} games, overall draw rate {shown['draws'].sum() / shown['games'].sum():.4f}")

    print("\n=== How often the draw-rate clip D <= 2*min(E, 1-E) was binding on val ===")
    print(f"Elo s=400, w=0 : {clipped_fixed} games")
    print(f"Elo fitted     : {clipped_fit} games")

    for name in list(models)[2:]:
        print(f"\n=== Draw calibration on val: {name} ===")
        print(results[name]["draw_calibration"].round(4).to_string())
    print("\n=== Draw calibration on val: a. class priors ===")
    print(results["a. class priors"]["draw_calibration"].round(4).to_string())


if __name__ == "__main__":
    main()
