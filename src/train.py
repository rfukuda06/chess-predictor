"""Models, fitted on train and scored on val. The test split is never used here.

Usage:
    python3 src/features.py   # once; writes data/features.csv
    python3 src/train.py

Models
    M1   rating_diff
    M2   rating_diff + raw_form_diff
    M3   rating_diff + adj_form_diff
    M4a  rating_diff + abs_rating_diff + avg_rating
    M4b  M4a + both players' smoothed draw rates
    M4c  M4b + long_run_diff
    M4d  M4c + round
    M5   gradient boosting on the M4d features

M1-M4d are multinomial logistic regressions with scikit-learn defaults (L2,
C=1) on standardised features. M5 is HistGradientBoostingClassifier with
max_depth=3, learning_rate=0.05, early stopping on scikit-learn's built-in
random 10% holdout taken from TRAIN (val is never used for stopping), at most
1000 trees, fixed seed. Nothing is tuned.

Missing values
  * Missing pre-game rating (same rule as the baselines): the game is left
    out of fitting and predicted with the training class priors. It is never
    dropped from scoring.
  * Missing raw_form_diff (a player with no earlier game in the dataset): set
    to 0, "no evidence of a form difference", so M1-M3 are fitted and scored
    on the same games. No other model feature can be missing once the rating
    is present.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baselines import class_priors, fit_draw_table, fit_elo, predict_elo
from evaluate import CLASSES, evaluate, per_game_log_loss

ROOT = Path(__file__).resolve().parent.parent
FEATURES_CSV = ROOT / "data" / "features.csv"

ELO = "Elo baseline (fitted)"
M4A = ["rating_diff", "abs_rating_diff", "avg_rating"]
M4B = M4A + ["white_smoothed_draw_rate", "black_smoothed_draw_rate"]
M4C = M4B + ["long_run_diff"]
M4D = M4C + ["round"]

# name -> (kind, feature columns)
MODELS = {
    "M1 rating": ("logistic", ["rating_diff"]),
    "M2 + raw form": ("logistic", ["rating_diff", "raw_form_diff"]),
    "M3 + adj form": ("logistic", ["rating_diff", "adj_form_diff"]),
    "M4a rating x3": ("logistic", M4A),
    "M4b + draw rates": ("logistic", M4B),
    "M4c + long run": ("logistic", M4C),
    "M4d + round": ("logistic", M4D),
    "M5 boosting (M4d feats)": ("boosting", M4D),
}
FORM_MODELS = ["M1 rating", "M2 + raw form", "M3 + adj form"]
NEW_MODELS = ["M4a rating x3", "M4b + draw rates", "M4c + long run", "M4d + round", "M5 boosting (M4d feats)"]

N_BOOTSTRAP = 2000
SEED = 0

# NumPy 2.0 on Apple Silicon emits spurious "divide by zero / overflow in
# matmul" warnings from its BLAS backend even when every value is finite.
# They are silenced around the scikit-learn calls only; the fitted
# coefficients and the predicted probabilities are asserted finite instead.
QUIET = {"divide": "ignore", "over": "ignore", "invalid": "ignore"}


def has_rating(df):
    return df["rating_diff"].notna().to_numpy()


def design(df, columns):
    """Feature matrix for the games that have ratings. Only raw_form_diff can
    still be missing there; it is set to 0."""
    X = df.loc[has_rating(df), columns]
    if "raw_form_diff" in columns:
        X = X.fillna({"raw_form_diff": 0.0})
    assert X.notna().all().all(), "unexpected missing feature"
    return X.to_numpy(dtype=float)


def fit_model(kind, train, columns):
    if kind == "logistic":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    else:
        model = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, early_stopping=True, max_iter=1000, random_state=SEED
        )
    with np.errstate(**QUIET):
        model.fit(design(train, columns), train.loc[has_rating(train), "outcome"])
    return model


def predict(model, df, columns, priors):
    """(n, 3) probabilities in CLASSES order; class priors where the rating is missing."""
    proba = np.tile(priors, (len(df), 1))
    order = [list(model.classes_).index(c) for c in CLASSES]
    with np.errstate(**QUIET):
        proba[has_rating(df)] = model.predict_proba(design(df, columns))[:, order]
    return proba  # evaluate() asserts these are finite and sum to 1


def fit_all(train, other_sets, model_names):
    """Fit the Elo baseline and the named models on `train`. Returns
    probabilities for train and each DataFrame in `other_sets`, and the models."""
    priors = class_priors(train)
    s, w = fit_elo(train)
    draw_table = fit_draw_table(train)
    sets = {"train": train, **other_sets}
    probas = {name: {ELO: predict_elo(df, s, w, draw_table, priors)[0]} for name, df in sets.items()}
    models = {}
    for model_name in model_names:
        kind, columns = MODELS[model_name]
        models[model_name] = fit_model(kind, train, columns)
        for name, df in sets.items():
            probas[name][model_name] = predict(models[model_name], df, columns, priors)
    return probas, models


def score_table(sets, probas, model_names):
    rows = []
    for model_name in model_names:
        row = {"model": model_name}
        for name, df in sets.items():
            r = evaluate(df["outcome"], probas[name][model_name])
            row[f"{name}_log_loss"] = r["log_loss"]
            row[f"{name}_accuracy"] = r["accuracy"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def bootstrap_difference(y, proba_a, proba_b, rng):
    """Paired bootstrap over games of (A minus B). A negative log-loss
    difference means A is better."""
    y = np.asarray(y)
    y_idx = np.array([CLASSES.index(c) for c in y])
    d_loss = per_game_log_loss(y, proba_a) - per_game_log_loss(y, proba_b)
    d_acc = (proba_a.argmax(1) == y_idx).astype(float) - (proba_b.argmax(1) == y_idx).astype(float)
    idx = rng.integers(0, len(y), size=(N_BOOTSTRAP, len(y)))
    loss_lo, loss_hi = np.percentile(d_loss[idx].mean(axis=1), [2.5, 97.5])
    acc_lo, acc_hi = np.percentile(d_acc[idx].mean(axis=1), [2.5, 97.5])
    return d_loss.mean(), loss_lo, loss_hi, d_acc.mean(), acc_lo, acc_hi


def comparison_table(y, probas, pairs, rng):
    rows = []
    for a, b in pairs:
        d, lo, hi, da, alo, ahi = bootstrap_difference(y, probas[a], probas[b], rng)
        rows.append(
            {
                "A": a, "minus B": b,
                "d_log_loss": d,
                "95% interval": f"[{lo:+.4f}, {hi:+.4f}]",
                "excludes 0": "yes" if (lo > 0 or hi < 0) else "no",
                "d_accuracy": da,
                "95% interval (acc)": f"[{alo:+.4f}, {ahi:+.4f}]",
            }
        )
    return pd.DataFrame(rows).set_index(["A", "minus B"])


def coefficient_table(models, model_names):
    rows = []
    for name in model_names:
        lr = models[name].named_steps["logisticregression"]
        assert np.isfinite(lr.coef_).all()
        for k, col in enumerate(MODELS[name][1]):
            coef = dict(zip(lr.classes_, lr.coef_[:, k]))
            rows.append({"model": name, "feature": col, "win": coef["win"], "draw": coef["draw"], "loss": coef["loss"]})
    return pd.DataFrame(rows).set_index(["model", "feature"])


def main():
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 60)
    rng = np.random.default_rng(SEED)

    df = pd.read_csv(FEATURES_CSV)
    train = df[df["split"] == "train"].reset_index(drop=True)
    val = df[df["split"] == "val"].reset_index(drop=True)
    # Test is deliberately not used anywhere in this script.
    sets = {"train": train, "val": val}

    print(f"train: {len(train)} games ({int(has_rating(train).sum())} with ratings, used for fitting)")
    print(f"val:   {len(val)} games ({int((~has_rating(val)).sum())} without a rating -> class priors)")

    probas, models = fit_all(train, {"val": val}, list(MODELS))
    y_val = val["outcome"]

    # =============================================================== Part 1
    print("\n" + "=" * 100)
    print("PART 1. Does recent form add anything beyond ratings?  (M1, M2, M3)")
    print("=" * 100)
    print(f"raw_form_diff missing (set to 0): train {train['raw_form_diff'].isna().mean():.1%}, val {val['raw_form_diff'].isna().mean():.1%}")
    print("\n--- Log loss and accuracy ---")
    print(score_table(sets, probas, [ELO] + FORM_MODELS).round(4).to_string())

    form_pairs = [("M2 + raw form", "M1 rating"), ("M3 + adj form", "M1 rating"), ("M3 + adj form", "M2 + raw form")]
    print(f"\n--- Differences on val, all {len(val)} games (paired bootstrap, {N_BOOTSTRAP} resamples; d_log_loss < 0 means A is better) ---")
    print(comparison_table(y_val, probas["val"], [("M1 rating", ELO)] + form_pairs, rng).round(4).to_string())

    full = lambda d: ((d["white_form_n"] == 5) & (d["black_form_n"] == 5)).to_numpy()
    train_full = train[full(train)].reset_index(drop=True)
    val_full = val[full(val)].reset_index(drop=True)
    print(f"\n--- Games where both players have a full 5-game history: "
          f"train {len(train_full)} ({len(train_full) / len(train):.1%}), val {len(val_full)} ({len(val_full) / len(val):.1%}) ---")
    print("(i) same models, scored on the full-history val games")
    subset = {name: p[full(val)] for name, p in probas["val"].items()}
    print(comparison_table(val_full["outcome"], subset, form_pairs, rng).round(4).to_string())
    print("(ii) models refitted on the full-history train games only")
    probas_full, _ = fit_all(train_full, {"val": val_full}, FORM_MODELS)
    print(comparison_table(val_full["outcome"], probas_full["val"], form_pairs, rng).round(4).to_string())

    # =============================================================== Part 2
    print("\n" + "=" * 100)
    print("PART 2. Richer models  (M4a-M4d logistic, M5 gradient boosting)")
    print("=" * 100)
    print("\n--- Log loss and accuracy ---")
    print(score_table(sets, probas, [ELO, "M1 rating"] + NEW_MODELS).round(4).to_string())

    gb = models["M5 boosting (M4d feats)"]
    print(f"\nM5: early stopping ended at {gb.n_iter_} trees (cap 1000), on a random 10% holdout of train.")

    print(f"\n--- Each model minus M1, on val ({len(val)} games; d_log_loss < 0 means the model is better) ---")
    print(comparison_table(y_val, probas["val"], [(m, "M1 rating") for m in NEW_MODELS], rng).round(4).to_string())
    print(f"\n--- Each model minus the Elo baseline, on val ---")
    print(comparison_table(y_val, probas["val"], [(m, ELO) for m in ["M1 rating"] + NEW_MODELS], rng).round(4).to_string())
    print(f"\n--- Each step minus the previous one, on val ---")
    steps = ["M1 rating"] + NEW_MODELS
    print(comparison_table(y_val, probas["val"], list(zip(steps[1:], steps[:-1])), rng).round(4).to_string())

    print("\n--- Per-class precision / recall on val ---")
    rows = []
    for name in [ELO, "M1 rating"] + NEW_MODELS:
        pc = evaluate(y_val, probas["val"][name])["per_class"]
        rows.append({"model": name, **{f"{m[:4]}_{c}": pc.loc[c, m] for c in CLASSES for m in ("precision", "recall")},
                     "n_pred_draw": int(pc.loc["draw", "n_predicted"])})
    print(pd.DataFrame(rows).set_index("model").round(4).to_string(na_rep="-"))

    print("\n--- Logistic coefficients (per 1 standard deviation of the feature), M4d ---")
    print(coefficient_table(models, ["M4d + round"]).round(4).to_string())

    for name in [ELO, "M4d + round", "M5 boosting (M4d feats)"]:
        print(f"\n--- Draw calibration on val: {name} ---")
        print(evaluate(y_val, probas["val"][name])["draw_calibration"].round(4).to_string())


if __name__ == "__main__":
    main()
