"""Look up each player's true pre-game blitz rating from their game archives.

Usage:
    python3 src/fetch_player_history.py

Why: the API only reports a player's rating *after* a game. Deriving pre-game
ratings from Titled Tuesday games alone leaves the first event with no ratings
at all, and gives stale ratings to anyone who played other blitz games since
their last Titled Tuesday game. This script instead reads each player's monthly
archive (/pub/player/{username}/games/{YYYY}/{MM}) and, for every game in
data/games.csv, takes the rating after that player's most recent rated standard
blitz game that ENDED BEFORE the game started. That is exactly the rating the
player sat down with, and it uses no information from the game itself.

Reads   data/games.csv
Writes  data/pre_game_ratings.csv   (one row per game and colour)
Cache   data/raw/player_history/    (slimmed archives; re-runs are offline)
"""

import csv
import gzip
import json
import threading
import time
import urllib.error
import urllib.request
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

API = "https://api.chess.com/pub/player"
ROOT = Path(__file__).resolve().parent.parent
GAMES_CSV = ROOT / "data" / "games.csv"
OUT_CSV = ROOT / "data" / "pre_game_ratings.csv"
CACHE_DIR = ROOT / "data" / "raw" / "player_history"

HEADERS = {
    "User-Agent": "chess-predictor (take-home project script)",
    "Accept-Encoding": "gzip",
}
WORKERS = 3  # Chess.com may rate-limit parallel requests; keep this small.
MAX_LOOKBACK_MONTHS = 12  # how far before an event to search for a blitz game

_print_lock = threading.Lock()
unavailable = {}  # url -> API message, for archives the API would not serve


class Unavailable(Exception):
    pass


_failed = set()


def http_get_json(url):
    """GET JSON with retries. Raises Unavailable on 404.

    A 404 means either the account no longer exists or (seen for a few
    player-months) a persistent server-side error. Both are recorded in
    `unavailable` and are NOT cached, so they are never mistaken for "this
    player had no games that month".
    """
    err = None
    for attempt in range(7):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
            return json.loads(body.decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                try:
                    body = e.read()
                    if e.headers.get("Content-Encoding") == "gzip":
                        body = gzip.decompress(body)
                    message = json.loads(body.decode("utf-8")).get("message", "")
                except Exception:
                    message = ""
                unavailable[url] = message[:60]
                raise Unavailable(url)
            if e.code != 429 and e.code < 500:
                raise
            err = e
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            err = e
        wait = 2 ** attempt
        with _print_lock:
            print(f"    {url}: {err} -> retrying in {wait}s")
        time.sleep(wait)
    raise RuntimeError(f"Giving up on {url}: {err}")


def cached(path, build):
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    if str(path) in _failed:
        return []
    try:
        data = build()
    except Unavailable:
        _failed.add(str(path))  # remembered for this run only, never cached
        return []
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{threading.get_ident()}.tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(data, f)
    tmp.replace(path)
    return data


def month_history(username, month):
    """Rated standard blitz games of `username` in `month` ("YYYY-MM").

    Returns [[end_time, rating_after, game_url], ...] sorted by end_time.
    Only this slim form is cached; a raw archive is ~2 MB per player-month.
    """

    def build():
        year, mm = month.split("-")
        data = http_get_json(f"{API}/{username}/games/{year}/{mm}")
        rows = []
        for g in data.get("games", []):
            # Only these games move the standard blitz rating.
            if not (g.get("rated") and g.get("rules") == "chess" and g.get("time_class") == "blitz"):
                continue
            for colour in ("white", "black"):
                if g[colour]["username"].lower() == username:
                    rows.append([g["end_time"], g[colour]["rating"], g["url"]])
        rows.sort()
        return rows

    return cached(CACHE_DIR / username / f"{month}.json.gz", build)


def archive_months(username):
    """Months ("YYYY-MM") in which the player has any games at all."""

    def build():
        data = http_get_json(f"{API}/{username}/games/archives")
        return sorted("-".join(u.rstrip("/").split("/")[-2:]) for u in data.get("archives", []))

    return cached(CACHE_DIR / username / "archives.json.gz", build)


def run_parallel(fn, items, label):
    items = sorted(set(items))
    if not items:
        return
    done = [0]
    started = time.time()

    def work(item):
        fn(*item)
        with _print_lock:
            done[0] += 1
            if done[0] % 250 == 0 or done[0] == len(items):
                print(f"  {label}: {done[0]}/{len(items)} ({time.time() - started:.0f}s)")

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(work, items))


def month_of(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m")


def months_back(month, n):
    year, mm = map(int, month.split("-"))
    idx = year * 12 + (mm - 1) - n
    return f"{idx // 12:04d}-{idx % 12 + 1:02d}"


def last_before(rows, game_url, start_time):
    """Latest [end_time, rating, url] row that ended by `start_time`, excluding the game itself."""
    i = bisect_right(rows, [start_time, float("inf"), ""])
    while i > 0:
        i -= 1
        if rows[i][2] != game_url:  # never the game itself
            return rows[i]
    return None


def find_source(username, game_url, start_time, fetched, dataset_rows):
    """Most recent blitz game of `username` that ended before `start_time`.

    Looks in two places and takes whichever game is later:
      * the player's archives, walking back month by month from the game's month;
      * the Titled Tuesday games already in data/games.csv (`dataset_rows`),
        so a missing or broken archive can never make the result worse than
        using the dataset alone.
    Returns (source_row_or_None, month_that_must_be_fetched_first_or_None).
    """
    from_dataset = last_before(dataset_rows, game_url, start_time)
    event_month = month_of(start_time)
    for back in range(MAX_LOOKBACK_MONTHS + 1):
        month = months_back(event_month, back)
        if back > 0:
            # Only months the API says exist are worth a request.
            if (username, "archives") not in fetched:
                return None, (username, "archives")
            if month not in archive_months(username):
                continue
        if (username, month) not in fetched:
            return None, (username, month)
        from_archive = last_before(month_history(username, month), game_url, start_time)
        if from_archive:
            if from_dataset and from_dataset[0] > from_archive[0]:
                return from_dataset, None
            return from_archive, None
    return from_dataset, None


def main():
    with open(GAMES_CSV, newline="", encoding="utf-8") as f:
        games = list(csv.DictReader(f))

    # One target per (game, colour).
    targets = []
    for g in games:
        for colour in ("white", "black"):
            targets.append((g["game_url"], colour, g[f"{colour}_username"], int(g["start_time"])))

    # Each player's Titled Tuesday games from the dataset, as [end_time, rating_after, url].
    dataset_rows = defaultdict(list)
    for g in games:
        for colour in ("white", "black"):
            dataset_rows[g[f"{colour}_username"]].append(
                [int(g["end_time"]), int(g[f"{colour}_rating_after"]), g["game_url"]]
            )
    for rows in dataset_rows.values():
        rows.sort()

    fetched = set()

    def fetch(username, what):
        if what == "archives":
            archive_months(username)
        else:
            month_history(username, what)

    # Step 1: the month of every event each player took part in.
    needed = {(u, month_of(t)) for _, _, u, t in targets}
    print(f"{len(games)} games, {len({u for u, _ in needed})} players")
    step = 1
    results = {}
    while needed:
        print(f"Step {step}: fetching {len(needed)} player archives")
        run_parallel(fetch, needed, f"step {step}")
        fetched |= needed
        # Resolve what we can; collect what must still be fetched (walking back
        # a month at a time for players with no earlier game that month).
        needed = set()
        for game_url, colour, username, start in targets:
            if (game_url, colour) in results:
                continue
            source, todo = find_source(username, game_url, start, fetched, dataset_rows[username])
            if todo:
                needed.add(todo)
            else:
                results[(game_url, colour)] = source
        step += 1

    # Sanity: each Titled Tuesday game should itself appear in the player's
    # archive (otherwise username matching or filtering went wrong).
    in_archive = 0
    for game_url, _, username, start in targets:
        if any(r[2] == game_url for r in month_history(username, month_of(start))):
            in_archive += 1
    print(f"\nDataset games found in the player's own archive: {in_archive}/{len(targets)}")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["game_url", "colour", "username", "rating_pre", "source_game_url", "source_end_time"])
        for game_url, colour, username, start in targets:
            src = results[(game_url, colour)]
            if src:
                assert src[0] <= start and src[2] != game_url
                w.writerow([game_url, colour, username, src[1], src[2], src[0]])
            else:
                w.writerow([game_url, colour, username, "", "", ""])
    if unavailable:
        reasons = defaultdict(int)
        for message in unavailable.values():
            reasons[message] += 1
        players = {u.split("/player/")[1].split("/")[0] for u in unavailable}
        print(f"Archives the API would not serve: {len(unavailable)} requests, {len(players)} players")
        for message, n in sorted(reasons.items(), key=lambda kv: -kv[1])[:5]:
            print(f"  {n:4d} x {message!r}")
    missing = sum(1 for v in results.values() if v is None)
    print(f"Pre-game rating found for {len(targets) - missing}/{len(targets)} player-games")
    print(f"Wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
