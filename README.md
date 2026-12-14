# Predicting Titled Tuesday game outcomes


Chess.com AI/ML take-home, Option A: predict win / draw / loss for White in
Titled Tuesday blitz games using only information available before the game.


Result Summary: Ratings carry almost all the signal. A fitted Elo
baseline scores 0.7851 log loss and 68.9% accuracy on two held-out
tournaments. The final model, a six-feature logistic regression, improves log
loss to 0.7805 (95% interval for the gain: 0.0015 to 0.0077) but is 0.15
points worse on accuracy and never predicts a draw. It gives slightly
better probabilities, not better picks. Recent form adds nothing once ratings
are known.


## How to run


```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 run.py
```


`run.py` rebuilds everything from the two committed CSVs in about 45 seconds,
offline: data preparation, baselines, features, leakage tests, models on
validation, and the final test evaluation written to `results/`. A fresh clone
reproduces `results/` byte for byte (verified on macOS, Python 3.9.6 only).


The two download scripts (`src/fetch_data.py`, `src/fetch_player_history.py`)
are optional. They regenerate the CSVs from the Chess.com API in about 10
minutes, and may not match exactly later because accounts close.


| File | Purpose |
|---|---|
| `src/fetch_data.py`, `src/fetch_player_history.py` | Download games and each player's rating history |
| `src/prepare_data.py` | Pre-game ratings and the train / validation / test split |
| `src/features.py` | Feature table, built from past games only |
| `tests/test_leakage.py` | Tests that no feature uses the future |
| `src/baselines.py`, `src/train.py` | Baselines and models, scored on validation |
| `src/final_test.py` | The single test evaluation |
| `NOTES.md` | Detailed working log: every decision, surprise and table |


## Data


13 Titled Tuesday blitz events, Sep 8 to Dec 1, 2026: 27,584 games and 1,585
players. White wins 48.5%, Black 43.3%, draws 8.2%.


The main leakage trap: the API's `rating` is the rating after the game.
Using it would leak the result. The pre-game rating is instead the rating
after the player's most recent rated blitz game that ended before this one
started, looked up from their monthly archives. Only 33 of 55,168
player-games have no rating; those games are never dropped, they are
predicted with the class shares of the games the model was fitted on.


## Split


Whole tournaments, in time order. A random split would put games from the
same event, and the same player's same-day results, on both sides.


| Split | Events | Games |
|---|---|---|
| Train | Sep 8 to Nov 3 (9) | 19,671 |
| Validation | Nov 10, Nov 17 | 4,042 |
| Test | Nov 24, Dec 1 | 3,871 |


Validation was used for every modelling choice. The final model was chosen
and committed before the test split was scored, and nothing was changed
afterwards.


## Features and leakage control


Each game's features use only games that ended before it started.


| Feature | Meaning |
|---|---|
| `rating_diff` | White's pre-game rating minus Black's |
| `abs_rating_diff`, `avg_rating` | Size of the gap and level of the game (mostly for draws) |
| Smoothed draw rate, per player | Share of earlier games drawn, shrunk toward the training average |
| `long_run_diff` | How far each player has scored above their Elo expectation over all earlier games, shrunk toward zero |


`tests/test_leakage.py` rebuilds the features from truncated copies of the
data (cut off mid-round) and checks they match, and checks that flipping the
result of any game not yet finished changes no feature of a game already
started.


## Models and results


Everything is compared on 3-class log loss, because no model ever makes draw
its top pick, so accuracy barely separates them. Nothing was tuned.


Models were refitted on train + validation and scored once on test:


| Model | Test log loss | Test accuracy |
|---|---|---|
| Class shares only | 0.9260 | 46.5% |
| Higher-rated player wins | n/a | 68.8% |
| Standard Elo (scale 400) + draw table | 0.8021 | 68.8% |
| Fitted Elo baseline (scale 606, White +35) + draw table | 0.7851 | 68.9% |
| Logistic: rating difference only | 0.7837 | 68.9% |
| Logistic: + rating-adjusted recent form | 0.7835 | 68.8% |
| Final: six-feature logistic regression | 0.7805 | 68.7% |
| Gradient-boosted trees, same features plus round | 0.7819 | 68.7% |


- Standard Elo is overconfident here. Underdogs score far more than the
 400-point scale predicts; fitting the scale gives about 600. Fitting the
 scale and White's advantage is worth more than everything added after it.
- The Elo baseline turns expected score into three probabilities using
 the draw rate of training games with a similar rating gap.
- The final model's gain is small but consistent: 0.0055 on validation,
 0.0045 on test, lower log loss in 10 of 11 rounds and every rating-gap band.
- Boosted trees were not measurably better than the logistic model on
 validation and worse on test, so the simpler model was chosen.
- Draws are not predictable as picks. All 329 test draws are predicted as
 a win or a loss. The draw probabilities are reasonably calibrated (8.1%
 predicted against 8.5% observed).


![Accuracy by round](results/accuracy_by_round.png)


Accuracy falls from 85% in round 1 to about 60% in late rounds, as Swiss
pairing matches players more closely. A headline accuracy figure mostly
reflects easy early-round mismatches.


## Does recent form matter?


This was the question I set out to test: does out-performing expectations in
your last five games predict the next one, beyond what ratings say?


No. Neither raw form nor rating-adjusted form changed validation log loss
by more than 0.0002, and the test split agrees. The likely reason is that the
rating already updates after every game, so recent results are absorbed into
it. What does help slightly is long-run over-performance across all earlier
games, which suggests some players are persistently a little under-rated.


## Limitations


- Two-event test window. Differences between periods (about 0.02 log
 loss between validation and test) are four times the model's gain.
- Intervals are optimistic. The bootstrap resamples games independently,
 but games share players and events.
- The long-run feature was proposed after an exploratory look at
 validation. The test split was not involved, and the test result agrees.
- Unexplained drift. White's win share falls from 49.1% (train) to 46.5%
 (test) while ratings predict it flat. I could not explain it.
- One format. The fitted Elo scale and the scarcity of close games may
 not carry over to other formats.


## Main decisions and trade-offs


- Split by whole tournament, in time order. This matches how the model
 would be used and avoids same-event leakage. The cost is a small test
 window: two events each for validation and test, so scores are noisy.
- Exact pre-game ratings from each player's full history. Worth about 10
 minutes of API calls and the most complex script in the project, because
 the alternative (the previous Titled Tuesday rating) left the first event
 with no ratings and gave stale ones elsewhere.
- Few features, all from past games in the dataset. I left out the live
 stats and profile endpoints because they describe the player today, not
 at game time. The cost is thin history early in the training period.
- Logistic regression over boosted trees, no tuning. The trees were not
 measurably better on validation, and with two validation events tuning
 would mostly fit noise.
- No extra weight on draws. Weighting would likely make the model pick
 draws sometimes, at the cost of worse probabilities (not tested). I chose
 calibrated probabilities and accept zero draw picks.
- Honest view of quality. The model is a slightly better-calibrated Elo.
 Against standard Elo it looks much better than it is; against a fitted Elo
 the real gain is under 1% in log loss, with slightly worse accuracy.


## Reflections and next steps


- Most of the value was in the data step, not the model. Finding that
 API ratings are post-game mattered more than any modelling choice.
- The null result on form is the most useful finding. I expected form to
 help; a controlled comparison with intervals is what shows it does not.
- With more time I would collect more events so the test window is
 larger, build history features from all blitz games rather than only
 Titled Tuesday, bootstrap by event, add player titles, and look into the
 White win-share drift.





