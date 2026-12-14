"""Reproduce everything from the committed CSVs with one command:

    python3 run.py

Runs, in order, and stops at the first step that fails:
    src/prepare_data.py     data/games.csv + data/pre_game_ratings.csv -> data/prepared.csv
    src/baselines.py        baselines on validation
    src/features.py         data/prepared.csv -> data/features.csv
    tests/test_leakage.py   leakage tests
    src/train.py            models on validation
    src/final_test.py       final evaluation on test -> results/

No network access is needed. The two fetch scripts (src/fetch_data.py and
src/fetch_player_history.py) re-download the committed CSVs from the
Chess.com API and are deliberately not part of this command.

Tested with Python 3.9.6 and the exact versions in requirements.txt.
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "src/prepare_data.py",
    "src/baselines.py",
    "src/features.py",
    "tests/test_leakage.py",
    "src/train.py",
    "src/final_test.py",
]


def main():
    for i, step in enumerate(STEPS, 1):
        print(f"\n{'#' * 100}\n# Step {i}/{len(STEPS)}: {step}\n{'#' * 100}", flush=True)
        started = time.time()
        code = subprocess.run([sys.executable, str(ROOT / step)], cwd=ROOT).returncode
        if code != 0:
            sys.exit(f"\nFAILED at step {i}/{len(STEPS)}: {step} (exit code {code}). Later steps were not run.")
        print(f"# done in {time.time() - started:.0f}s", flush=True)
    print(f"\nAll {len(STEPS)} steps succeeded. Tables and figures are in results/.")


if __name__ == "__main__":
    main()
