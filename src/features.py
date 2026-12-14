"""Build the pre-game feature table.

Usage:
    python3 src/prepare_data.py   # once; writes data/prepared.csv
    python3 src/features.py       # writes data/features.csv, one row per game

THE RULE: a game's features may only use games that ENDED BEFORE IT STARTED.
The code is organised so this is visible rather than clever: for each player
we walk through their games in time order, compute the features for a game
from `history` (the games already walked past), and only then add the game
to `history`. An assertion checks every history game ended before the current
game started.

Features (per player, prefixed white_/black_, plus white-minus-black diffs):
  rating_pre        pre-game blitz rating (from prepare_data.py)
  score_before      tournament points before this round, from this event's
                    earlier games in the dataset
  raw_form          mean score (1 / 0.5 / 0) over the player's last 5 Titled
                    Tuesday games in the dataset. Empty if they have none.
  adj_form          over the same last 5 games: sum of (score - expected
                    score) / 5. Expected score is the Elo formula from
                    baselines.py with s, w fitted on TRAIN ONLY. Dividing by 5
                    even when fewer games exist treats the missing games as
                    "performed exactly as rated" (0), which shrinks thin
                    histories toward neutral. 0 with no history.
  form_n            how many games (0-5) raw_form / adj_form are based on
  prior_games       number of earlier games in the dataset (kept for
                    inspection; not used as a model feature)
  long_run          sum of (score - expected score) over ALL earlier games in
                    the dataset, divided by (number of those games + 10).
                    The +10 shrinks short histories toward 0. Earlier games
                    with no expected score (a missing rating) are skipped:
                    not in the sum and not in the count.
  smoothed_draw_rate  (earlier draws + 10 x train draw rate) / (earlier games
                    + 10). Equals the train draw rate with no history, and
                    is never empty. The train draw rate is the share of draws
                    in the train split only.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from baselines import expected_score, fit_elo

ROOT = Path(__file__).resolve().parent.parent
PREPARED_CSV = ROOT / "data" / "prepared.csv"
OUT_CSV = ROOT / "data" / "features.csv"

FORM_WINDOW = 5
PRIOR_STRENGTH = 10  # pseudo-games used to shrink long_run and the draw rate
WHITE_SCORE = {"win": 1.0, "draw": 0.5, "loss": 0.0}

# Printed at the end so the form features can be checked by hand.
EXAMPLE_PLAYER = "kaidanov"
EXAMPLE_TOURNAMENT = "titled-tuesday-blitz-september-15-2026-31095525"

PLAYER_FEATURES = ["score_before", "raw_form", "adj_form", "form_n", "prior_games", "long_run", "smoothed_draw_rate"]


def player_games(games, s, w):
    """One row per (game, player): what happened in that game from that
    player's point of view. `expected` is the player's Elo expected score,
    computed from PRE-game ratings only (empty if either rating is missing)."""
    white_expected = expected_score(
        (games["white_rating_pre"] - games["black_rating_pre"]).astype(float), s, w
    )
    white_score = games["outcome"].map(WHITE_SCORE)
    common = games[["game_url", "tournament", "round", "start_time", "end_time"]]
    white = common.assign(
        colour="white",
        username=games["white_username"],
        opponent=games["black_username"],
        rating_pre=games["white_rating_pre"],
        opponent_rating_pre=games["black_rating_pre"],
        score=white_score,
        expected=white_expected,
    )
    black = common.assign(
        colour="black",
        username=games["black_username"],
        opponent=games["white_username"],
        rating_pre=games["black_rating_pre"],
        opponent_rating_pre=games["white_rating_pre"],
        score=1 - white_score,
        expected=1 - white_expected,  # the two expected scores sum to 1
    )
    return pd.concat([white, black], ignore_index=True)


def features_from_history(history, tournament, start_time, train_draw_rate):
    """Features for one player's next game, from their earlier games only.

    `history` is the list of that player's earlier games (dicts), oldest first.
    """
    # The rule, enforced: everything we use ended before this game started.
    assert all(g["end_time"] <= start_time for g in history), "history game not finished yet"

    # Tournament points so far: this event's earlier games.
    score_before = sum(g["score"] for g in history if g["tournament"] == tournament)

    # Form: the last 5 games, across events.
    recent = history[-FORM_WINDOW:]
    form_n = len(recent)
    raw_form = sum(g["score"] for g in recent) / form_n if form_n else np.nan

    # Rating-adjusted form: how much better than expected the player scored.
    # A game with no expected score (a missing rating) contributes 0, the same
    # as a game that does not exist: both mean "no evidence either way".
    surprises = [g["score"] - g["expected"] for g in recent if not np.isnan(g["expected"])]
    adj_form = sum(surprises) / FORM_WINDOW

    # Long-run over/under-performance: the same "surprise", over ALL earlier
    # games with an expected score, shrunk toward 0 by 10 pseudo-games.
    all_surprises = [g["score"] - g["expected"] for g in history if not np.isnan(g["expected"])]
    long_run = sum(all_surprises) / (len(all_surprises) + PRIOR_STRENGTH)

    # Draw rate over all earlier games, shrunk toward the train draw rate.
    prior_games = len(history)
    draws = sum(1 for g in history if g["score"] == 0.5)
    smoothed_draw_rate = (draws + PRIOR_STRENGTH * train_draw_rate) / (prior_games + PRIOR_STRENGTH)

    return {
        "score_before": score_before,
        "raw_form": raw_form,
        "adj_form": adj_form,
        "form_n": form_n,
        "prior_games": prior_games,
        "long_run": long_run,
        "smoothed_draw_rate": smoothed_draw_rate,
    }


def build_player_features(long, train_draw_rate):
    """Walk each player's games in time order; features first, then remember the game."""
    rows = []
    long = long.sort_values(["username", "start_time"], kind="mergesort")
    for username, games in long.groupby("username", sort=False):
        history = []
        for game in games.to_dict("records"):
            feats = features_from_history(history, game["tournament"], game["start_time"], train_draw_rate)
            rows.append({"game_url": game["game_url"], "colour": game["colour"], **feats})
            history.append(game)  # only now does this game become "the past"
    return pd.DataFrame(rows)


def build_features(games, s, w, train_draw_rate):
    """`s`, `w` (Elo) and `train_draw_rate` must come from the train split only."""
    long = player_games(games, s, w)
    per_player = build_player_features(long, train_draw_rate)

    out = games[
        ["game_url", "tournament", "split", "round", "start_time", "white_username", "black_username", "outcome",
         "white_rating_pre", "black_rating_pre"]
    ].copy()
    for colour in ("white", "black"):
        side = per_player[per_player["colour"] == colour].set_index("game_url")[PLAYER_FEATURES]
        side = side.add_prefix(f"{colour}_").reindex(out["game_url"])
        assert side.notna().any(axis=1).all(), "a game is missing its per-player features"
        for col in side.columns:
            out[col] = side[col].values

    white_r = out["white_rating_pre"].astype(float)
    black_r = out["black_rating_pre"].astype(float)
    out["rating_diff"] = white_r - black_r
    out["abs_rating_diff"] = out["rating_diff"].abs()
    out["avg_rating"] = (white_r + black_r) / 2
    out["score_diff"] = out["white_score_before"] - out["black_score_before"]
    out["raw_form_diff"] = out["white_raw_form"] - out["black_raw_form"]
    out["adj_form_diff"] = out["white_adj_form"] - out["black_adj_form"]
    out["long_run_diff"] = out["white_long_run"] - out["black_long_run"]
    return out, long


FEATURE_COLUMNS = (
    ["rating_diff", "abs_rating_diff", "avg_rating", "round", "score_diff", "raw_form_diff", "adj_form_diff",
     "long_run_diff"]
    + [f"{c}_{f}" for f in ["rating_pre"] + PLAYER_FEATURES for c in ("white", "black")]
)


def print_report(features):
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 100)

    print("\n=== Share missing, per feature and split ===")
    missing = features[FEATURE_COLUMNS].isna().groupby(features["split"]).mean().T[["train", "val", "test"]]
    missing["all"] = features[FEATURE_COLUMNS].isna().mean()
    print(missing.round(4).to_string())

    print("\n=== Basic stats (all splits) ===")
    stats = features[FEATURE_COLUMNS].astype(float).describe(percentiles=[0.05, 0.5, 0.95]).T
    stats["count"] = stats["count"].astype(int)
    print(stats.round(3).to_string())

    print("\n=== History depth by split (median per player-game) ===")
    depth = features.groupby("split")[["white_prior_games", "white_form_n"]].median().loc[["train", "val", "test"]]
    depth["share_form_n_below_5"] = (
        (features["white_form_n"] < 5).groupby(features["split"]).mean()
        + (features["black_form_n"] < 5).groupby(features["split"]).mean()
    ) / 2
    print(depth.round(3).to_string())


def print_example(features, long, username, tournament):
    """Everything needed to recompute one player's form values by hand."""
    mine = long[long["username"] == username].sort_values("start_time").reset_index(drop=True)
    mine["event"] = mine["tournament"].str.extract(r"blitz-(\w+-\d+)-2026")[0]
    mine["surprise"] = mine["score"] - mine["expected"]

    rows = []
    for colour in ("white", "black"):
        f = features[features[f"{colour}_username"] == username]
        rows.append(f[["game_url"] + [f"{colour}_{c}" for c in PLAYER_FEATURES]].set_axis(["game_url"] + PLAYER_FEATURES, axis=1))
    mine = mine.merge(pd.concat(rows), on="game_url")

    first = mine.index[mine["tournament"] == tournament][0]
    last = mine.index[mine["tournament"] == tournament][-1]
    shown = mine.loc[max(first - FORM_WINDOW, 0):last]
    cols = ["event", "round", "colour", "opponent", "rating_pre", "opponent_rating_pre", "score", "expected", "surprise",
            "score_before", "raw_form", "adj_form", "form_n", "prior_games", "long_run", "smoothed_draw_rate"]
    print(f"\n=== Worked example: {username}, {tournament} (plus the {FORM_WINDOW} games before it) ===")
    print("score/expected/surprise describe THAT game. The columns from score_before onward are that")
    print("game's FEATURES, computed only from the rows above it.")
    print(shown[cols].round(3).to_string(index=False))
    print("Check: raw_form = mean of `score` in the 5 rows above; adj_form = sum of `surprise` in the 5 rows above / 5.")
    print(f"       long_run = sum of `surprise` over ALL earlier games / (prior_games + {PRIOR_STRENGTH}), skipping games with no expected score;")
    print(f"       smoothed_draw_rate = (earlier draws + {PRIOR_STRENGTH} x train draw rate) / (prior_games + {PRIOR_STRENGTH}).")


def train_constants(games):
    """The only quantities learned from outcomes that the features use, all
    from the train split: Elo s and w, and the overall draw rate."""
    train = games[games["split"] == "train"]
    s, w = fit_elo(train)
    return s, w, float((train["outcome"] == "draw").mean())


def main():
    games = pd.read_csv(PREPARED_CSV)
    games = games.sort_values(["tournament_start", "round", "start_time", "game_url"]).reset_index(drop=True)

    # Elo parameters for the expected score: fitted on the train split only.
    s, w, train_draw_rate = train_constants(games)
    print(f"Fitted on train only: Elo s = {s:.1f}, w = {w:.1f}; draw rate = {train_draw_rate:.4f}")

    features, long = build_features(games, s, w, train_draw_rate)
    assert len(features) == len(games) and features["game_url"].is_unique

    print_report(features)
    print_example(features, long, EXAMPLE_PLAYER, EXAMPLE_TOURNAMENT)

    features.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {len(features)} games x {len(features.columns)} columns to {OUT_CSV}")


if __name__ == "__main__":
    main()
