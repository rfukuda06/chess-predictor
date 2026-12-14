"""Download Titled Tuesday games from Chess.com's Published Data API.

Usage:
    python3 src/fetch_data.py

Raw API responses are cached (gzipped) under data/raw/, so re-running only
downloads what is missing. The flattened result is written to data/games.csv,
one row per game.

IMPORTANT (leakage): the `rating` the API reports for each player in a game is
the rating *after* that game was rated, not before. The columns are therefore
named `*_rating_after` and must not be used directly as a feature for the same
game. Pre-game ratings are reconstructed in the feature step.
"""

import csv
import gzip
import json
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = "https://api.chess.com/pub/tournament"
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_CSV = ROOT / "data" / "games.csv"

# Titled Tuesday (blitz) events, Sep-Dec 2026, in chronological order.
# The numeric suffix is Chess.com's tournament id and cannot be derived from
# the date; slugs were looked up via /pub/player/{username}/tournaments.
TOURNAMENTS = [
    "titled-tuesday-blitz-september-08-2026-31085409",
    "titled-tuesday-blitz-september-15-2026-31095525",
    "titled-tuesday-blitz-september-22-2026-31114901",
    "titled-tuesday-blitz-september-29-2026-31124315",
    "titled-tuesday-blitz-october-06-2026-31133575",
    "titled-tuesday-blitz-october-13-2026-31163803",
    "titled-tuesday-blitz-october-20-2026-31175863",
    "titled-tuesday-blitz-october-27-2026-31182943",
    "titled-tuesday-blitz-november-03-2026-31201855",
    "titled-tuesday-blitz-november-10-2026-31221249",
    "titled-tuesday-blitz-november-17-2026-31235051",
    "titled-tuesday-blitz-november-24-2026-31235151",
    "titled-tuesday-blitz-december-01-2026-31245474",
]

DRAW_RESULTS = {
    "agreed",
    "repetition",
    "stalemate",
    "insufficient",
    "50move",
    "timevsinsufficient",
}

HEADERS = {"User-Agent": "chess-predictor (take-home project script)"}


def fetch_json(url, cache_path):
    """GET a JSON document, using an on-disk gzip cache."""
    if cache_path.exists():
        with gzip.open(cache_path, "rt", encoding="utf-8") as f:
            return json.load(f)

    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            # 429 = rate limited; 5xx = transient. Anything else is a real error.
            if e.code != 429 and e.code < 500:
                raise
            err = e
        except (urllib.error.URLError, TimeoutError) as e:
            err = e
        wait = 2 ** attempt
        print(f"    {err} -> retrying in {wait}s")
        time.sleep(wait)
    else:
        raise RuntimeError(f"Giving up on {url}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(data, f)
    tmp.replace(cache_path)
    time.sleep(0.2)  # be polite: requests are made serially
    return data


def pgn_tag(pgn, tag):
    m = re.search(r'\[%s "([^"]*)"\]' % tag, pgn or "")
    return m.group(1) if m else ""


def outcome_for_white(white_result, black_result):
    if white_result == "win":
        return "win"
    if black_result == "win":
        return "loss"
    if white_result in DRAW_RESULTS:
        return "draw"
    raise ValueError(f"Unknown result pair: {white_result!r} / {black_result!r}")


def game_row(game, slug, tournament, round_no):
    pgn = game.get("pgn", "")
    white, black = game["white"], game["black"]

    # Start time comes from the PGN; the JSON only carries end_time.
    start = ""
    date, clock = pgn_tag(pgn, "UTCDate"), pgn_tag(pgn, "UTCTime")
    if date and clock:
        dt = datetime.strptime(f"{date} {clock}", "%Y.%m.%d %H:%M:%S")
        start = int(dt.replace(tzinfo=timezone.utc).timestamp())

    return {
        "tournament": slug,
        "tournament_start": tournament["start_time"],
        "round": round_no,
        "game_url": game["url"],
        "start_time": start,
        "end_time": game["end_time"],
        "time_control": game["time_control"],
        "rated": game["rated"],
        "white_username": white["username"].lower(),
        "black_username": black["username"].lower(),
        "white_rating_after": white["rating"],
        "black_rating_after": black["rating"],
        "white_result": white["result"],
        "black_result": black["result"],
        "termination": pgn_tag(pgn, "Termination"),
        "outcome": outcome_for_white(white["result"], black["result"]),
    }


def collect_tournament(slug):
    raw = RAW_DIR / slug
    tournament = fetch_json(f"{API}/{slug}", raw / "tournament.json.gz")
    rows = []
    for round_no in range(1, tournament["settings"]["total_rounds"] + 1):
        rnd = fetch_json(f"{API}/{slug}/{round_no}", raw / f"round_{round_no:02d}.json.gz")
        for group_url in rnd.get("groups", []):
            group_no = group_url.rstrip("/").split("/")[-1]
            group = fetch_json(
                group_url, raw / f"round_{round_no:02d}_group_{group_no}.json.gz"
            )
            for game in group.get("games", []):
                rows.append(game_row(game, slug, tournament, round_no))
    return rows


def main():
    all_rows = []
    for slug in TOURNAMENTS:
        rows = collect_tournament(slug)
        print(f"{slug}: {len(rows)} games")
        all_rows.extend(rows)

    # Drop exact duplicates (defensive) and sort chronologically.
    unique = {r["game_url"]: r for r in all_rows}
    rows = sorted(unique.values(), key=lambda r: (r["tournament_start"], r["round"], r["game_url"]))

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} games from {len(TOURNAMENTS)} tournaments to {OUT_CSV}")


if __name__ == "__main__":
    main()
