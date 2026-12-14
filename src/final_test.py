"""Final evaluation on the held-out test split. Meant to be run ONCE.

Usage:
    python3 src/features.py     # once; writes data/features.csv
    python3 src/final_test.py   # fits on train + val, scores test, writes results/

The final model (M4c) was chosen on validation and committed before this
script was ever run on test. Every model and baseline is refitted on
train + val and scored on test. The feature table is used as it is: its
constants (Elo s and w, the draw rate used for smoothing) come from train only.

    python3 src/final_test.py --rehearsal DIR
runs the identical code fitted on train and scored on val, writing to DIR.
It exists so the script could be debugged without looking at test.

Outputs (results/)
    report.txt               everything printed below
    models.csv               all models on test
    by_round.csv             M4c and Elo baseline, by round
    by_rating_gap.csv        M4c and Elo baseline, by rating-gap band
    confusion_matrix.csv     M4c
    draw_calibration.csv     M4c
    white_win_share.csv      the White win-share check
    accuracy_by_round.png, draw_calibration.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from baselines import (  # noqa: E402
    class_priors, expected_score, fit_draw_table, fit_elo, predict_elo, predict_higher_rated, predict_priors,
)
from evaluate import CLASSES, evaluate  # noqa: E402
from train import ELO, MODELS, N_BOOTSTRAP, SEED, bootstrap_difference, fit_all, has_rating  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FEATURES_CSV = ROOT / "data" / "features.csv"

FINAL = "M4c + long run"  # pre-selected on validation
PRIORS, HIGHER, ELO_FIXED = "Class priors", "Higher rated wins", "Elo s=400, w=0"

# Rating-gap bands (|white - black| pre-game rating), fixed before the run.
GAP_EDGES = [0, 100, 200, 300, 400, np.inf]
GAP_LABELS = ["0-99", "100-199", "200-299", "300-399", "400+"]

# Chart colours: validated categorical pair (colour-blind safe), neutral inks.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

_lines = []


def out(text=""):
    print(text)
    _lines.append(str(text))


def show(df, decimals=4):
    out(df.round(decimals).to_string(na_rep="-"))


# ------------------------------------------------------------------ tables


def gap_band(df):
    band = pd.cut(df["abs_rating_diff"], GAP_EDGES, labels=GAP_LABELS, right=False).astype(object)
    return band.fillna("no rating")


def grouped_scores(df, probas, groups, names):
    """Log loss and accuracy of each named model within each group."""
    rows = []
    for key in pd.unique(groups):
        mask = (groups == key).to_numpy()
        row = {"group": key, "games": int(mask.sum()), "draw_rate": float((df.loc[mask, "outcome"] == "draw").mean())}
        for name, short in names.items():
            r = evaluate(df.loc[mask, "outcome"], probas[name][mask])
            row[f"{short}_log_loss"] = r["log_loss"]
            row[f"{short}_accuracy"] = r["accuracy"]
        rows.append(row)
    table = pd.DataFrame(rows).set_index("group")
    table["log_loss_diff"] = table.iloc[:, 2] - table.iloc[:, 4]  # final minus baseline
    return table


def confusion_matrix(y_true, proba):
    predicted = np.array(CLASSES)[proba.argmax(axis=1)]
    table = pd.crosstab(pd.Categorical(y_true, CLASSES), pd.Categorical(predicted, CLASSES), dropna=False)
    table.index.name, table.columns.name = "actual", "predicted"
    return table


def white_win_share_check(df, fit_label, score_label):
    """Why does White win less often in the later splits?

    For each split: what happened, how the rating gaps and colours fell, and
    what the TRAIN-fitted Elo baseline expects given only those ratings. If
    the expected win share falls by as much as the actual one, the rating
    gaps / colour allocation explain the drop.
    """
    train = df[df["split"] == "train"]
    s, w = fit_elo(train)
    draw_table = fit_draw_table(train)
    priors = class_priors(train)
    rows = []
    for split in ["train", "val", "test"]:
        d = df[df["split"] == split]
        rated = d[has_rating(d)]
        expected = predict_elo(rated, s, w, draw_table, priors)[0]
        white_higher = rated["rating_diff"] > 0
        white_score = rated["outcome"].map({"win": 1.0, "draw": 0.5, "loss": 0.0})
        rows.append(
            {
                "split": split,
                "games": len(d),
                "white_win_share": (d["outcome"] == "win").mean(),
                "draw_share": (d["outcome"] == "draw").mean(),
                "black_win_share": (d["outcome"] == "loss").mean(),
                "mean_rating_diff": rated["rating_diff"].mean(),
                "median_rating_diff": rated["rating_diff"].median(),
                "white_higher_rated_share": white_higher.mean(),
                "expected_white_win_share": expected[:, 0].mean(),
                "actual_minus_expected_win": (rated["outcome"] == "win").mean() - expected[:, 0].mean(),
                "white_score": white_score.mean(),
                "expected_white_score": expected_score(rated["rating_diff"].to_numpy(float), s, w).mean(),
                "win_share_when_white_higher": (rated.loc[white_higher, "outcome"] == "win").mean(),
                "win_share_when_white_lower": (rated.loc[~white_higher, "outcome"] == "win").mean(),
                "higher_rated_player_win_share": (
                    ((rated["outcome"] == "win") & white_higher) | ((rated["outcome"] == "loss") & ~white_higher)
                ).mean(),
            }
        )
    return pd.DataFrame(rows).set_index("split").T


# ----------------------------------------------------------------- figures


def style_axes(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0, labelsize=10)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def plot_accuracy_by_round(by_round, path, score_label):
    rounds = by_round.index.astype(int)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    style_axes(ax)
    # The two lines nearly coincide; the baseline is drawn dashed on top so both stay visible.
    ax.plot(rounds, by_round["final_accuracy"] * 100, color=BLUE, linewidth=2, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, label="M4c (final model)")
    ax.plot(rounds, by_round["elo_accuracy"] * 100, color=ORANGE, linewidth=2, linestyle=(0, (4, 3)), marker="s",
            markersize=5, markeredgecolor="white", markeredgewidth=1, label="Elo baseline")
    ax.set_xticks(list(rounds))
    ax.set_xlabel("Round", color=INK_2, fontsize=10)
    ax.set_ylabel("Accuracy (%)", color=INK_2, fontsize=10)
    lo = min(by_round["final_accuracy"].min(), by_round["elo_accuracy"].min()) * 100
    hi = max(by_round["final_accuracy"].max(), by_round["elo_accuracy"].max()) * 100
    ax.set_ylim(np.floor(lo / 5) * 5 - 5, np.ceil(hi / 5) * 5 + 5)
    ax.set_title(f"Accuracy by round on the {score_label} split", color=INK, fontsize=13, loc="left", pad=14)
    ax.legend(frameon=False, fontsize=10, labelcolor=INK_2, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_draw_calibration(calibration, path, score_label):
    predicted = calibration["predicted"].to_numpy() * 100
    observed = calibration["observed"].to_numpy() * 100
    n = calibration["games"].to_numpy()
    # 95% binomial interval on each observed rate.
    half = 1.96 * np.sqrt(calibration["observed"] * (1 - calibration["observed"]) / n).to_numpy() * 100
    top = np.ceil(max((observed + half).max(), predicted.max()) / 5) * 5

    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=150)
    style_axes(ax)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.plot([0, top], [0, top], color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(top * 0.98, top * 0.74, "perfect calibration", color=INK_2, fontsize=9, ha="right", va="top")
    ax.errorbar(predicted, observed, yerr=half, fmt="none", ecolor=BLUE, elinewidth=1.5, alpha=0.45)
    ax.scatter(predicted, observed, s=64, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("Predicted draw probability (%)", color=INK_2, fontsize=10)
    ax.set_ylabel("Observed draw rate (%)", color=INK_2, fontsize=10)
    ax.set_title(f"M4c draw calibration on the {score_label} split", color=INK, fontsize=13, loc="left", pad=30)
    ax.text(0, 1.02, f"Each dot is a tenth of the games (about {int(np.median(n))}); bars are 95% intervals",
            transform=ax.transAxes, color=INK_2, fontsize=9, va="bottom")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# -------------------------------------------------------------------- main


def main():
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 60)
    rng = np.random.default_rng(SEED)

    rehearsal = "--rehearsal" in sys.argv
    if rehearsal:
        out_dir = Path(sys.argv[sys.argv.index("--rehearsal") + 1])
        fit_splits, score_split = ["train"], "val"
    else:
        out_dir = ROOT / "results"
        fit_splits, score_split = ["train", "val"], "test"
    out_dir.mkdir(parents=True, exist_ok=True)
    fit_label = " + ".join(fit_splits)

    df = pd.read_csv(FEATURES_CSV)
    fit = df[df["split"].isin(fit_splits)].reset_index(drop=True)
    score = df[df["split"] == score_split].reset_index(drop=True)
    y = score["outcome"]

    out(f"FINAL EVALUATION{' (REHEARSAL)' if rehearsal else ''}: fitted on {fit_label}, scored on {score_split}")
    out(f"fit:   {len(fit)} games ({int(has_rating(fit).sum())} with ratings, used for fitting)")
    out(f"score: {len(score)} games ({int((~has_rating(score)).sum())} without a rating -> class priors, not dropped)")

    # ------------------------------------------------ fit everything once
    probas, models = fit_all(fit, {"score": score}, list(MODELS))
    priors = class_priors(fit)
    draw_table = fit_draw_table(fit)
    s_fit, w_fit = fit_elo(fit)
    for split_name, d in (("train", fit), ("score", score)):
        probas[split_name][PRIORS] = predict_priors(d, priors)
        probas[split_name][HIGHER] = predict_higher_rated(d, priors)
        probas[split_name][ELO_FIXED] = predict_elo(d, 400, 0, draw_table, priors)[0]
    out(f"Elo refitted on {fit_label}: s = {s_fit:.1f}, w = {w_fit:.1f}")
    out(f"M5 early stopping ended at {models['M5 boosting (M4d feats)'].n_iter_} trees")

    # -------------------------------------------------------- all models
    order = [PRIORS, HIGHER, ELO_FIXED, ELO] + list(MODELS)
    rows = []
    for name in order:
        r_fit = evaluate(fit["outcome"], probas["train"][name])
        r = evaluate(y, probas["score"][name])
        pc = r["per_class"]
        rows.append(
            {
                "model": name,
                "pre_selected": "<== FINAL" if name == FINAL else "",
                "fit_log_loss": r_fit["log_loss"],
                f"{score_split}_log_loss": r["log_loss"],
                f"{score_split}_accuracy": r["accuracy"],
                "prec_win": pc.loc["win", "precision"], "rec_win": pc.loc["win", "recall"],
                "prec_draw": pc.loc["draw", "precision"], "rec_draw": pc.loc["draw", "recall"],
                "prec_loss": pc.loc["loss", "precision"], "rec_loss": pc.loc["loss", "recall"],
            }
        )
    table = pd.DataFrame(rows).set_index("model")
    # "Higher rated wins" is a hard 0/1 prediction: log loss is not meaningful.
    table.loc[HIGHER, ["fit_log_loss", f"{score_split}_log_loss"]] = np.nan
    out(f"\n=== All models on {score_split} ({len(score)} games) ===")
    show(table)
    table.to_csv(out_dir / "models.csv")

    d, lo, hi, da, alo, ahi = bootstrap_difference(y, probas["score"][FINAL], probas["score"][ELO], rng)
    out(f"\n=== {FINAL} minus {ELO} on {score_split} (paired bootstrap over games, {N_BOOTSTRAP} resamples) ===")
    out(f"log loss : {d:+.4f}   95% interval [{lo:+.4f}, {hi:+.4f}]   (negative = final model better)")
    out(f"accuracy : {da:+.4f}   95% interval [{alo:+.4f}, {ahi:+.4f}]")

    # ------------------------------------------------- slices: M4c vs Elo
    names = {FINAL: "final", ELO: "elo"}
    by_round = grouped_scores(score, probas["score"], score["round"], names).sort_index()
    by_round.index.name = "round"
    out(f"\n=== By round: {FINAL} (final) vs {ELO} (elo); log_loss_diff = final minus elo ===")
    show(by_round)
    by_round.to_csv(out_dir / "by_round.csv")

    by_gap = grouped_scores(score, probas["score"], gap_band(score), names)
    by_gap = by_gap.reindex([g for g in GAP_LABELS + ["no rating"] if g in by_gap.index])
    by_gap.index.name = "rating_gap"
    out(f"\n=== By rating gap |white - black|: final vs elo ===")
    show(by_gap)
    by_gap.to_csv(out_dir / "by_rating_gap.csv")

    # ------------------------------------------------------ M4c in detail
    final = evaluate(y, probas["score"][FINAL])
    cm = confusion_matrix(y, probas["score"][FINAL])
    out(f"\n=== {FINAL}: confusion matrix on {score_split} (rows = actual, columns = predicted) ===")
    out(cm.to_string())
    cm.to_csv(out_dir / "confusion_matrix.csv")

    out(f"\n=== {FINAL}: draw calibration on {score_split} ===")
    show(final["draw_calibration"])
    final["draw_calibration"].to_csv(out_dir / "draw_calibration.csv")
    out(f"mean predicted P(draw) {probas['score'][FINAL][:, 1].mean():.4f} vs observed draw rate {(y == 'draw').mean():.4f}")

    # ------------------------------------------------- White win share
    out("\n=== White's win share by split: do rating gaps / colour allocation explain it? ===")
    out("'expected' = Elo baseline fitted on TRAIN ONLY, applied to each split's pre-game ratings.")
    white = white_win_share_check(df, fit_label, score_split)
    if rehearsal:
        white = white.drop(columns="test")  # the rehearsal must not look at test outcomes
    show(white)
    white.to_csv(out_dir / "white_win_share.csv")

    # ----------------------------------------------------------- figures
    plot_accuracy_by_round(by_round, out_dir / "accuracy_by_round.png", score_split)
    plot_draw_calibration(final["draw_calibration"], out_dir / "draw_calibration.png", score_split)
    # Relative path for results/ so the committed report is identical on any machine.
    shown = out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir
    out(f"\nWrote tables and figures to {shown}/")
    (out_dir / "report.txt").write_text("\n".join(_lines) + "\n")


if __name__ == "__main__":
    main()
