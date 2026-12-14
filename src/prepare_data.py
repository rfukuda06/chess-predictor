"""Turn data/games.csv into data/prepared.csv: leakage-free pre-game ratings
and a chronological train/val/test split.

Usage:
    python3 src/fetch_player_history.py   # once; writes data/pre_game_ratings.csv
    python3 src/prepare_data.py

Why this step exists: the rating the Chess.com API reports for a game is the
player's rating *after* that game. The pre-game rating is instead the rating
after the player's most recent earlier rated blitz game (any game, not only
Titled Tuesday), looked up from their archives by fetch_player_history.py.
If no earlier game is found the pre-game rating is left empty; we never fall
back to the same game's rating_after.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IN_CSV = ROOT / "data" / "games.csv"
PRE_CSV = ROOT / "data" / "pre_game_ratings.csv"
OUT_CSV = ROOT / "data" / "prepared.csv"

# Whole tournaments are assigned to a split, in time order.
# Anything not listed here is train (Sep 8 .. Nov 3, 9 events).
VAL_EVENTS = ("november-10-2026", "november-17-2026")
TEST_EVENTS = ("november-24-2026", "december-01-2026")
EXPECTED_EVENTS = {"train": 9, "val": 2, "test": 2}
SPLITS = ["train", "val", "test"]

ORDER = ["tournament_start", "round", "start_time"]


def assign_split(slug):
    if any(tag in slug for tag in VAL_EVENTS):
        return "val"
    if any(tag in slug for tag in TEST_EVENTS):
        return "test"
    return "train"


def dataset_only_ratings(games):
    """Old method, kept only as a cross-check: rating_after of the player's
    previous game within data/games.csv. Returns a Series indexed like the
    long (game, colour) table: (game_url, colour) -> rating."""
    sides = []
    for colour in ("white", "black"):
        side = games[["game_url"] + ORDER].copy()
        side["colour"] = colour
        side["username"] = games[f"{colour}_username"]
        side["rating_after"] = games[f"{colour}_rating_after"]
        sides.append(side)
    long = pd.concat(sides, ignore_index=True)
    long = long.sort_values(["username"] + ORDER + ["game_url"], kind="mergesort")
    long["dataset_pre"] = long.groupby("username", sort=False)["rating_after"].shift(1)
    return long.set_index(["game_url", "colour"])["dataset_pre"]


def add_pre_game_ratings(games):
    """Add {colour}_rating_pre, {colour}_pre_source, {colour}_pre_days_since.

    Ratings come from data/pre_game_ratings.csv (src/fetch_player_history.py):
    the rating after the player's most recent rated blitz game that ended
    before this game started, whether or not that game was a Titled Tuesday
    game. Empty if no such game was found; never this game's own rating_after.
    """
    pre = pd.read_csv(PRE_CSV)
    assert len(pre) == 2 * len(games), "pre_game_ratings.csv does not match games.csv; re-run fetch_player_history.py"
    assert not pre.duplicated(["game_url", "colour"]).any()

    game_tournament = games.set_index("game_url")["tournament"]
    for colour in ("white", "black"):
        side = pre[pre["colour"] == colour].set_index("game_url").reindex(games["game_url"])
        assert (side["username"].values == games[f"{colour}_username"].values).all()
        has_source = side["rating_pre"].notna().values

        # Where did the rating come from?
        source_tournament = side["source_game_url"].map(game_tournament).values
        this_tournament = games["tournament"].values
        source = pd.Series("outside_game", index=games.index)
        source[pd.notna(source_tournament) & (source_tournament == this_tournament)] = "same_tournament"
        source[pd.notna(source_tournament) & (source_tournament != this_tournament)] = "earlier_titled_tuesday"
        source[~has_source] = "none"

        days = (games["start_time"].values - side["source_end_time"].values) / 86400
        games[f"{colour}_rating_pre"] = side["rating_pre"].astype("Int64").values
        games[f"{colour}_pre_source"] = source.values
        games[f"{colour}_pre_days_since"] = pd.Series(days).round(4).values
        games[f"{colour}_pre_source_game"] = side["source_game_url"].values

        # Every source game must have ENDED before the game it feeds started,
        # and must never be the game itself.
        assert (side["source_end_time"].values[has_source] <= games["start_time"].values[has_source]).all(), \
            "source game does not precede target"
        assert (side["source_game_url"].values[has_source] != games["game_url"].values[has_source]).all(), \
            "game used as its own source"
    n = games["white_rating_pre"].notna().sum() + games["black_rating_pre"].notna().sum()
    print(f"OK: all {n} source games ended before the game they feed started.")
    return games


def print_checks(df):
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    print("\n=== Games and outcome shares per split (outcome is for White) ===")
    per_split = df.groupby("split").agg(
        events=("tournament", "nunique"),
        games=("game_url", "size"),
        first_day=("date", "min"),
        last_day=("date", "max"),
    )
    shares = pd.crosstab(df["split"], df["outcome"], normalize="index")[["win", "draw", "loss"]]
    print(per_split.join(shares.round(4)).loc[SPLITS])

    df = df.assign(
        white_missing=df["white_rating_pre"].isna(),
        black_missing=df["black_rating_pre"].isna(),
    )
    df["either_missing"] = df["white_missing"] | df["black_missing"]
    miss_cols = ["white_missing", "black_missing", "either_missing"]

    print("\n=== Share of games with a missing pre-game rating, per split ===")
    print(df.groupby("split")[miss_cols].mean().round(4).loc[SPLITS])

    print("\n=== Share of games with EITHER pre-game rating missing, per round x split ===")
    by_round = df.pivot_table(index="round", columns="split", values="either_missing", aggfunc="mean")
    print(by_round[SPLITS].round(4))

    print("\n=== Pre-game rating source (player-games) per split ===")
    source = pd.concat(
        [df[["split", f"{c}_pre_source"]].set_axis(["split", "source"], axis=1) for c in ("white", "black")]
    )
    print(pd.crosstab(source["split"], source["source"]).loc[SPLITS])

    # One row per (game, colour) for the remaining checks.
    long = pd.concat(
        [
            pd.DataFrame(
                {
                    "game_url": df["game_url"],
                    "colour": c,
                    "source": df[f"{c}_pre_source"],
                    "change": (df[f"{c}_rating_after"] - df[f"{c}_rating_pre"]).astype("float"),
                    "days": df[f"{c}_pre_days_since"],
                    "rating_pre": df[f"{c}_rating_pre"].astype("float"),
                }
            )
            for c in ("white", "black")
        ],
        ignore_index=True,
    )
    pct = [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]
    name = lambda q: f"p{round(q * 100):d}"

    print("\n=== rating_after - rating_pre (per-game rating change), by source ===")
    have = long[long["source"] != "none"]
    print(have.groupby("source")["change"].quantile(pct).unstack().rename(columns=name).round(0).astype(int))
    print(f"share with |change| > 30: {(have['change'].abs() > 30).mean():.4f}")

    print("\n=== Days between the source game ending and this game starting, by source ===")
    print(have.groupby("source")["days"].quantile([0, 0.25, 0.5, 0.75, 0.95, 1]).unstack().rename(columns=name).round(2))

    print("\n=== Cross-check against the old dataset-only method ===")
    old = dataset_only_ratings(df).reindex(pd.MultiIndex.from_frame(long[["game_url", "colour"]])).values
    both = pd.notna(old) & long["rating_pre"].notna().values
    diff = (long["rating_pre"].values - old)[both]
    same = long["source"].values[both] == "same_tournament"
    print(f"player-games with a rating under both methods: {both.sum()}")
    print(f"  source in same tournament:   {same.sum()}  identical: {(diff[same] == 0).mean():.4f}")
    print(f"  source outside the tournament: {(~same).sum()}  identical: {(diff[~same] == 0).mean():.4f}"
          f"  median |diff|: {pd.Series(diff[~same]).abs().median():.0f}"
          f"  p95 |diff|: {pd.Series(diff[~same]).abs().quantile(0.95):.0f}")
    print(f"ratings gained (old method had none): {(pd.isna(old) & long['rating_pre'].notna().values).sum()}")
    print(f"still missing: {long['rating_pre'].isna().sum()}")

    print("\n=== Data integrity ===")
    print(f"unrated games: {(~df['rated']).sum()}")
    appearances = pd.concat(
        [df[["tournament", "round", f"{c}_username"]].set_axis(["tournament", "round", "username"], axis=1) for c in ("white", "black")]
    )
    twice = appearances.duplicated(["tournament", "round", "username"]).sum()
    print(f"players appearing twice in one round: {twice}")
    print(f"duplicate game_url: {df['game_url'].duplicated().sum()}")


def main():
    games = pd.read_csv(IN_CSV)
    games = games.sort_values(ORDER + ["game_url"], kind="mergesort").reset_index(drop=True)

    games["split"] = games["tournament"].map(assign_split)
    games["date"] = pd.to_datetime(games["tournament_start"], unit="s").dt.date

    # The split must be whole tournaments, the expected sizes, and in time order.
    events = games.groupby("split")["tournament"].nunique().to_dict()
    assert events == EXPECTED_EVENTS, f"unexpected events per split: {events}"
    bounds = games.groupby("split")["tournament_start"].agg(["min", "max"])
    assert bounds.loc["train", "max"] < bounds.loc["val", "min"], "train overlaps val"
    assert bounds.loc["val", "max"] < bounds.loc["test", "min"], "val overlaps test"

    # Pre-game ratings use all earlier games regardless of split: that is past
    # information at prediction time, not leakage.
    prepared = add_pre_game_ratings(games)
    assert len(prepared) == len(games)

    print_checks(prepared)

    prepared.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {len(prepared)} games to {OUT_CSV}")


if __name__ == "__main__":
    main()
