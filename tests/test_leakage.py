"""Leakage tests for the feature table. Offline: no network access needed.

Usage:
    python3 src/prepare_data.py     # once; builds data/prepared.csv from the committed CSVs
    python3 tests/test_leakage.py   # or: pytest tests/

What is tested
  1. Truncation: for several cut-off times (some in the middle of a round),
     rebuild the features from only the games that started before the
     cut-off. They must be identical to the full-dataset features for those
     games. If any feature used a later game, the two would differ.
  2. Own outcome: flipping every result in a round must not change the
     features of that round's games (but must change later games' features).
  3. Unfinished games: at each cut-off, flipping the result of EVERY game not
     yet finished must not change the features of any game that has already
     started. (Stronger than 2: covers games running at the same time.)
  4. Pre-game ratings: every rating comes from a different game that ended
     before this game started.

The constants learned from train (Elo s and w, and the train draw rate used to
smooth draw rates) are computed once and held fixed in all rebuilds, exactly
as in features.py. Every column in features.FEATURE_COLUMNS is compared, so
new features are covered automatically.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import FEATURE_COLUMNS, build_features, train_constants  # noqa: E402

PREPARED_CSV = ROOT / "data" / "prepared.csv"
PRE_RATINGS_CSV = ROOT / "data" / "pre_game_ratings.csv"

FLIP = {"win": "loss", "loss": "win", "draw": "win"}  # every outcome changes
# (event index, round) pairs whose results are flipped in the own-outcome test:
# first round of the dataset, mid-event rounds in train/val/test, and a last round.
FLIPPED_ROUNDS = [(0, 1), (2, 6), (8, 11), (10, 3), (12, 7)]


def load():
    if not PREPARED_CSV.exists():
        sys.exit("data/prepared.csv not found. Run: python3 src/prepare_data.py")
    games = pd.read_csv(PREPARED_CSV)
    games = games.sort_values(["tournament_start", "round", "start_time", "game_url"]).reset_index(drop=True)
    return games, train_constants(games)


def features_of(games, constants):
    features, _ = build_features(games.reset_index(drop=True), *constants)
    return features.set_index("game_url")[FEATURE_COLUMNS].astype(float)


def cutoffs(games):
    """(label, unix time) pairs: mid-round, between rounds and between events,
    spread over train, val and test."""
    events = games.groupby("tournament")["tournament_start"].first().sort_values().index

    def round_start(event_no, round_no):
        g = games[(games["tournament"] == events[event_no]) & (games["round"] == round_no)]
        return int(g["start_time"].min())

    return [
        ("event 1, 3 min into round 2 (first event, games in progress)", round_start(0, 2) + 180),
        ("event 4, 4 min into round 6 (train, games in progress)", round_start(3, 6) + 240),
        ("event 7, exactly at the start of round 9 (train)", round_start(6, 9)),
        ("between events 9 and 10 (train/val boundary)", round_start(9, 1) - 3600),
        ("event 10, 2 min into round 4 (val, games in progress)", round_start(9, 4) + 120),
        ("event 13, 5 min into round 10 (test, games in progress)", round_start(12, 10) + 300),
    ]


def assert_same(expected, actual, what):
    """Exact equality, treating empty (NaN) cells as equal to each other."""
    actual = actual.reindex(expected.index)
    differs = ~((expected == actual) | (expected.isna() & actual.isna()))
    if differs.any().any():
        bad_cols = differs.any()[lambda x: x].index.tolist()
        raise AssertionError(f"{what}: {int(differs.any(axis=1).sum())} games differ in {bad_cols}")


def test_truncation_matches_full_dataset():
    games, constants = load()
    full = features_of(games, constants)
    for label, t in cutoffs(games):
        past = games[games["start_time"] < t]
        assert 0 < len(past) < len(games)
        assert_same(full.loc[past["game_url"]], features_of(past, constants), f"truncation at {label}")
        print(f"  ok  {label}: {len(past)} games rebuilt from the past only, identical")


def test_own_outcome_does_not_change_own_features():
    """Flip every result in one round at a time. No player appears twice in a
    round, so a flipped game is never in another flipped game's history: any
    change in that round's features could only come from a game's own result."""
    games, constants = load()
    full = features_of(games, constants)
    events = games.groupby("tournament")["tournament_start"].first().sort_values().index
    for event_no, round_no in FLIPPED_ROUNDS:
        in_round = (games["tournament"] == events[event_no]) & (games["round"] == round_no)
        assert not pd.concat([games.loc[in_round, "white_username"], games.loc[in_round, "black_username"]]).duplicated().any()
        flipped = games.copy()
        flipped.loc[in_round, "outcome"] = flipped.loc[in_round, "outcome"].map(FLIP)
        assert (flipped.loc[in_round, "outcome"] != games.loc[in_round, "outcome"]).all()

        urls = games.loc[in_round, "game_url"]
        after = features_of(flipped, constants)
        assert_same(full.loc[urls], after.loc[urls], f"own outcome, event {event_no + 1} round {round_no}")
        # Sanity: the flips must change SOMETHING later, or this test proves nothing.
        same = (full == after) | (full.isna() & after.isna())
        changed = int((~same).any(axis=1).sum())
        assert changed > 0, "flipping outcomes changed no later game: the test is not sensitive"
        print(f"  ok  event {event_no + 1} round {round_no}: flipped all {len(urls)} results, those games' features "
              f"unchanged ({changed} later games changed, as they should)")


def test_unfinished_games_do_not_affect_started_games():
    games, constants = load()
    full = features_of(games, constants)
    for label, t in cutoffs(games):
        unfinished = games["end_time"] > t  # includes games in progress at t and all later ones
        flipped = games.copy()
        flipped.loc[unfinished, "outcome"] = flipped.loc[unfinished, "outcome"].map(FLIP)
        started = games.loc[games["start_time"] <= t, "game_url"]
        assert_same(full.loc[started], features_of(flipped, constants).loc[started], f"unfinished games at {label}")
        in_progress = int((unfinished & (games["start_time"] <= t)).sum())
        print(f"  ok  {label}: flipped {int(unfinished.sum())} unfinished results "
              f"({in_progress} in progress), {len(started)} started games unchanged")


def test_pre_game_ratings_come_from_earlier_games():
    games, _ = load()
    pre = pd.read_csv(PRE_RATINGS_CSV)
    start = games.set_index("game_url")["start_time"]
    has = pre["rating_pre"].notna()
    assert has.sum() > 50000
    assert (pre.loc[has, "source_game_url"] != pre.loc[has, "game_url"]).all(), "a game supplies its own rating"
    assert (pre.loc[has, "source_end_time"] <= pre.loc[has, "game_url"].map(start)).all(), "rating source not finished"
    assert pre.loc[~has, ["source_game_url", "source_end_time"]].isna().all().all()
    # The ratings in the feature table are exactly these looked-up ratings.
    for colour in ("white", "black"):
        looked_up = pre[pre["colour"] == colour].set_index("game_url")["rating_pre"].reindex(games["game_url"])
        ours = games[f"{colour}_rating_pre"]
        assert ((looked_up.values == ours.values) | (looked_up.isna().values & ours.isna().values)).all()
    print(f"  ok  {int(has.sum())} pre-game ratings: each from a different game that ended before this one started")


TESTS = [
    test_truncation_matches_full_dataset,
    test_own_outcome_does_not_change_own_features,
    test_unfinished_games_do_not_affect_started_games,
    test_pre_game_ratings_come_from_earlier_games,
]

if __name__ == "__main__":
    failed = 0
    for test in TESTS:
        print(test.__name__)
        try:
            test()
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {e}")
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} leakage tests passed")
    sys.exit(1 if failed else 0)
