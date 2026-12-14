# Notes

Working notes: key decisions, surprises, and things I would do differently.
Added to as the project goes on. Numbers are from the run that produced the
committed data.

## 1. Data collection

- **Dataset:** 13 Titled Tuesday blitz events, Sep 8 – Dec 1, 2026; 27,584
  games, 1,585 players. More recent than the Feb/Mar examples in the brief.
- **Tournament IDs can't be derived from the date.** The slug ends in a
  numeric ID, so I looked the slugs up through several regular players'
  `/tournaments` endpoints and hardcoded the list in `fetch_data.py`.
- **No Sep 1 event was found** in five regulars' histories. Not investigated
  further; the dataset simply starts on Sep 8.
- **Committed data:** `data/games.csv` and `data/pre_game_ratings.csv` are
  tracked so the pipeline runs without ~20 minutes of API calls. Raw API
  responses and derived tables are git-ignored.

## 2. Pre-game ratings (the main leakage trap)

- **Surprise: the API's `rating` is the rating AFTER the game.** Verified by
  following one player through three rounds (rating fell after a loss and
  rose after a win, inside the same game record). Using it as a feature would
  leak the result. Columns are named `*_rating_after` so this can't be missed.
- **First attempt:** pre-game rating = `rating_after` of the player's previous
  game in the dataset. Problems: no rating for anyone in the first event
  (44% of train round-1 games missing), and stale ratings for a player's first
  game of each event (other blitz games in between are invisible).
- **Final approach:** `fetch_player_history.py` reads each player's monthly
  archives and takes the rating after their most recent rated standard blitz
  game that ended before the game started. Missing ratings fell from 1,585
  player-games to 33. Where the source is in the same tournament, old and new
  methods agree 100% (49,093 player-games), which validates the lookup.
- **Bug found and fixed:** a failed archive request (404) was first treated as
  "no games that month", silently giving two players an October rating for
  November games. Fix: failed requests are never cached as empty, and the
  lookup also considers the player's Titled Tuesday games already in the
  dataset and takes whichever is later.
- **Remaining gaps:** 33 player-games have no rating (new or deleted accounts,
  or no blitz game in the prior 12 months); 7 players' archives are not served
  by the API, so their first game of an event may use a week-old rating.
- **Large rating jumps are real.** 0.4% of games move a rating by more than 30
  points (up to +940); these are new accounts whose ratings are still settling.

## 3. Split

- Whole tournaments, in time order: train = Sep 8 – Nov 3 (9 events),
  val = Nov 10 and 17, test = Nov 24 and Dec 1. Random splitting would put
  games from the same event (and the same player's same-day form) on both
  sides.
- Pre-game ratings and history features may use earlier games across split
  boundaries: that is information available at prediction time.
- White's win share drifts down across splits (49.1% → 47.4% → 46.5%).
- Test was first scored in section 10, once, after the model was chosen.

## 4. Baselines (val, 4,042 games)

| Baseline | Log loss | Accuracy |
|---|---|---|
| Class priors | 0.9244 | 47.4% |
| Higher rated wins | – | 67.3% |
| Elo, s=400, w=0 + draw table | 0.8348 | 67.3% |
| Elo, fitted s=603, w=37 + draw table | 0.8044 | 67.4% |

- **Surprise: standard Elo (s=400) is badly miscalibrated here.** Underdogs
  score far more than it predicts (≈15% at a 490-point gap vs 6% predicted).
  The fitted scale is s≈603. Almost all the log-loss gain comes from this.
- **Surprise: evenly matched games are rare** (about 1% of games have a gap
  under 50; most are 100–400). This is Swiss pairing (top half of a score
  group plays the bottom half), confirmed on raw post-game ratings too.
  Consequence: the draw rate for close games rests on few examples.
- **No baseline ever predicts a draw** (max draw probability ≈19%), so draw
  recall is 0 and accuracy barely separates models. Log loss is the metric
  to compare on.
- **Probability floor (added after the first run).** The specified clip
  `D <= 2*min(E, 1-E)` can set the underdog's win probability to exactly 0.
  With s=400 three such val games cost 34.5 each and inflated the log loss to
  0.8566. Every class is now floored at 0.5% and renormalised. The value was
  picked up front, not tuned on val: in train, underdogs facing a 700+ point
  gap still won 5 of 88 games, so 0.5% is conservative, and a miss now costs
  at most 5.3. Effect on val: s=400 goes 0.8566 → 0.8348; fitted Elo is
  unchanged at 0.8044 (the floor touches 4 val games, none of them upsets).
- s and w were fitted by cross-entropy between White's score (1, ½, 0) and E
  (a two-parameter logistic regression); a grid search agrees.

## 5. Features (`features.py`)

- **How leakage is prevented:** for each player the script walks their games
  in time order, computes a game's features from the games already walked
  past, and only then adds the game to the history. An assertion checks every
  history game ended before the current one started.
- **Elo parameters for adjusted form are fitted on train only.** Caveat: train
  games' expected scores use parameters fitted on those same games. With two
  parameters and ~19,600 games this is negligible, but it is not strictly
  out-of-sample.
- **Fewer than 5 earlier games:**
  - `raw_form` = plain mean over the games that exist (1–5); empty with none.
    There is no natural neutral value to fill in (strong players average well
    above 0.5), so I left it empty rather than invent one.
  - `adj_form` = sum of (score − expected) over the last ≤5 games, **divided
    by 5 always**. Missing games count as 0, i.e. "performed exactly as
    rated". This shrinks thin histories toward neutral instead of letting one
    lucky game produce an extreme value, and the feature is never empty.
  - `form_n` (0–5) is kept so a model can tell thin histories apart.
- **A past game with a missing rating** has no expected score; it contributes
  0 to `adj_form`, same as a non-existent game.
- **Missing pre-game rating for the current game:** rating features are left
  empty (0.12% of games). Nothing is imputed in the feature table; that choice
  belongs to the model step.
- **Draw rate** was first the raw share over all earlier games (empty with
  none, noisy for small counts). Replaced in section 8 by a smoothed version.
- **`score_before` comes from games only.** Byes are not in the game data.
  Checked against final standings: 99.0% of player-events match exactly, the
  rest are off by one point (a bye).

### Surprises in the features

- **`score_diff` is almost always 0** (non-zero in 3.6% of games): Swiss pairs
  players on equal points. The per-player `score_before` still varies.
- **History depth differs by split.** Median earlier games: 18 in train, 43 in
  val, 48 in test, because the dataset starts on Sep 8. `form_n < 5` for 17%
  of train player-games vs 7% in val/test. `prior_games` and
  `prior_draw_rate` therefore mean something different early in train.
- **`adj_form_diff` is strongly negatively correlated with `rating_diff`**
  (−0.48 on train), and so with the result (−0.23). This is selection, not
  form hurting: Swiss pairs equal scores, so the player who over-performed
  to get there is usually the lower-rated one. After removing what Elo
  already explains, its correlation with the result is +0.012 — on its own,
  very little extra signal on train. To be tested properly in the model step.

## 6. Leakage tests (`tests/test_leakage.py`)

Offline, about 15 seconds. Four checks, all passing:

1. **Truncation:** at six cut-off times (four mid-round, across train, val and
   test), features rebuilt from only the games started before the cut-off are
   identical to the full-dataset features for those games.
2. **Own outcome:** flipping every result in a round leaves that round's
   features unchanged, while later games' features do change (so the test is
   sensitive).
3. **Unfinished games:** at each cut-off, flipping every result not yet final
   changes no feature of any game already started. This covers games running
   in parallel, which check 2 does not.
4. **Ratings:** every pre-game rating comes from a different game that ended
   before the game started.

- **My first version of the test was wrong, not the features.** It flipped
  2,000 random games at once and compared their own features, which failed
  because flipped games sat in each other's histories. Flipping one whole
  round at a time removes that (no player appears twice in a round).
- **Not covered:** the Elo parameters are fitted once on train and held fixed
  in the rebuilds, so the test does not exercise the (small) in-sample use of
  s and w on train games noted in section 5.

## 7. First models: does form add anything beyond ratings? (`train.py`)

Three multinomial logistic regressions, scikit-learn defaults, no tuning.
Fitted on train, scored on val (4,042 games). Test untouched.

| Model | Train log loss | Val log loss | Val accuracy |
|---|---|---|---|
| Elo baseline (fitted) | 0.7907 | 0.8044 | 67.4% |
| M1: rating_diff | 0.7921 | 0.8046 | 67.5% |
| M2: + raw_form_diff | 0.7921 | 0.8047 | 67.4% |
| M3: + adj_form_diff | 0.7920 | 0.8045 | 67.4% |

Val log-loss differences, paired bootstrap over games (2,000 resamples):

| Comparison | Difference | 95% interval |
|---|---|---|
| M2 − M1 | +0.0001 | [−0.0001, +0.0002] |
| M3 − M1 | −0.0002 | [−0.0007, +0.0003] |
| M3 − M2 | −0.0002 | [−0.0007, +0.0002] |

- **Answer: no.** Recent form, raw or rating-adjusted, adds nothing measurable
  beyond the rating difference. Every interval includes zero and the largest
  point estimate is 0.0002 log loss; even the favourable end of any interval
  is under 0.001. Accuracy does not move either.
- **Adjusted vs raw:** adjusted form gets a coefficient in the expected
  direction (a higher value favours White) roughly ten times the size of raw
  form's, so it is the better-behaved feature, but the gain is not
  distinguishable from zero.
- **Short histories don't explain it.** Restricted to games where both players
  have a full 5-game history (87% of val), the result is the same whether the
  models are reused or refitted on full-history train games only.
- **Why I think this is the right answer, not a bug:** pre-game ratings are
  already updated after every game (including the earlier rounds of the same
  event), so a player's last five results are largely absorbed into the
  rating itself. The earlier train-only check (correlation of adj_form_diff
  with the Elo residual = 0.012) pointed the same way.
- **M1 is no better than the Elo baseline** (difference +0.0002,
  interval [−0.0014, +0.0019]). The baseline's binned draw table and the
  logistic regression are equally good at this; train loss is slightly lower
  for the baseline because the draw table has more free parameters.
- **Choice: missing raw_form_diff is set to 0** (5.3% of train, 2.6% of val)
  so all three models are fitted and scored on the same games.
- **Caveat on the intervals:** the bootstrap resamples games independently,
  but games share players and events, so the true uncertainty is somewhat
  wider. That only strengthens a "no difference" conclusion.
- **Val is noticeably harder than train** for every model (≈0.805 vs ≈0.792),
  including the 2-parameter baseline, so it is a difference between the
  periods rather than overfitting.

## 8. Richer models (`train.py`, part 2)

Design decisions here were specified up front, not chosen from results.

**New features** (covered by the leakage tests, which compare every feature
column; still 4/4 passing):

- `long_run` = sum of (score − expected) over all earlier games in the
  dataset / (games + 10), per player, plus `long_run_diff`. Earlier games
  with no expected score (a missing rating) are skipped: not in the sum, not
  in the count (decision confirmed with the author; it affects ~33 games).
- `smoothed_draw_rate` = (earlier draws + 10 × train draw rate) / (earlier
  games + 10), per player. Replaces the raw draw rate. The train draw rate
  (0.0811) is computed from the train split only.
- No game counts are used as model features.

**Models.** M4a–M4d are multinomial logistic regressions (defaults, as M1).
M5 is `HistGradientBoostingClassifier`, max_depth 3, learning rate 0.05,
fixed seed, early stopping on scikit-learn's built-in random 10% holdout of
train with a 1,000-tree cap (cap and holdout confirmed with the author; val
is never used for stopping). It stopped at 41 trees. Nothing was tuned.

| Model | Train log loss | Val log loss | Val accuracy |
|---|---|---|---|
| Elo baseline (fitted) | 0.7907 | 0.8044 | 67.4% |
| M1: rating_diff | 0.7921 | 0.8046 | 67.5% |
| M4a: + abs_rating_diff, avg_rating | 0.7897 | 0.8025 | 67.5% |
| M4b: + both smoothed draw rates | 0.7888 | 0.8007 | 67.4% |
| M4c: + long_run_diff | 0.7880 | 0.7989 | 67.5% |
| M4d: + round | 0.7879 | 0.7986 | 67.5% |
| M5: boosting on M4d features | 0.7787 | 0.7982 | 67.6% |

Val log-loss differences (paired bootstrap over games, 2,000 resamples):

| Model | vs M1 | vs Elo baseline | vs previous step |
|---|---|---|---|
| M4a | −0.0022 [−0.0043, −0.0000] | −0.0020 [−0.0041, +0.0002] | −0.0022 [−0.0043, −0.0000] |
| M4b | −0.0040 [−0.0068, −0.0014] | −0.0038 [−0.0063, −0.0011] | −0.0018 [−0.0031, −0.0005] |
| M4c | −0.0057 [−0.0087, −0.0026] | −0.0055 [−0.0086, −0.0027] | −0.0018 [−0.0032, −0.0003] |
| M4d | −0.0060 [−0.0091, −0.0030] | −0.0058 [−0.0088, −0.0029] | −0.0003 [−0.0007, +0.0001] |
| M5 | −0.0065 [−0.0099, −0.0030] | −0.0062 [−0.0096, −0.0029] | −0.0005 [−0.0035, +0.0025] |

Observations (no final model has been picked):

- **The gains are real but small.** The best model improves val log loss by
  about 0.006 (0.7%) over the baseline; the intervals for M4b onward exclude
  zero. M4a against the Elo baseline does not quite.
- **Accuracy does not move** (67.4–67.6%, every interval includes zero) and
  **no model ever predicts a draw**. All of the gain is in probabilities,
  mostly the draw probability.
- **`round` adds nothing** (−0.0003, interval includes zero).
- **Boosting is not distinguishable from the logistic model** (M5 − M4d =
  −0.0005 [−0.0035, +0.0025]) and has the largest train/val gap
  (0.7787 vs 0.7982).
- **`long_run_diff` helps where 5-game form did not** (−0.0018, interval
  excludes zero). Caveats: the lower end of the interval is close to zero;
  history is much deeper in val than in train (median 43 vs 18 earlier
  games), so the feature is less shrunk there; and expected scores for train
  games use Elo parameters fitted on those games.
- **Coefficient directions in M4d are sensible:** draws become more likely as
  the average rating rises and as each player's draw rate rises, and less
  likely as the rating gap grows.
- **Draw calibration is fair, not perfect.** With ~404 games per bin, one
  standard error is about 1.4 points; M4d's worst bins are off by 2.3–2.7
  points in opposite directions, and M5 under-predicts draws by 1–2 points in
  most upper bins. Val's draw rate (8.5%) is above train's (8.1%).
- **Caveats on the intervals:** games are resampled independently although
  they share players and events, and several comparisons are made on the
  same val set, so borderline intervals should not be over-read.

## 9. Final model choice (made before any test scoring)

**Final model: M4c** — multinomial logistic regression on `rating_diff`,
`abs_rating_diff`, `avg_rating`, `white_smoothed_draw_rate`,
`black_smoothed_draw_rate`, `long_run_diff`.

Reasoning, from validation only:

- Each step up to M4c improved val log loss with an interval excluding zero
  (M4a → M4b → M4c: −0.0022, −0.0018, −0.0018).
- `round` (M4d) added nothing: −0.0003, interval [−0.0007, +0.0001].
- Gradient boosting (M5) was not distinguishable from the logistic model
  (M5 − M4d = −0.0005, interval [−0.0035, +0.0025]) and had the largest
  train/val gap, so the simpler, more interpretable model wins.

This choice was committed before the test split was scored by anything. The
test result is reported as it comes out; nothing is changed in response.

## 10. Final test evaluation (`final_test.py`, run once)

Every model refitted on train + val (23,713 games), scored on test (3,871
games; Nov 24 and Dec 1). Feature constants still from train only. The
script was debugged with a `--rehearsal` mode (fit on train, score val) and
committed before the single test run. Nothing was changed after seeing test.
Outputs are in `results/`.

| Model | Fit log loss | Test log loss | Test accuracy |
|---|---|---|---|
| Class priors | 0.9176 | 0.9260 | 46.5% |
| Higher rated wins | – | – | 68.8% |
| Elo, s=400, w=0 | 0.8218 | 0.8021 | 68.8% |
| Elo baseline (fitted, s=606, w=35) | 0.7928 | 0.7851 | 68.9% |
| M1: rating_diff | 0.7942 | 0.7837 | 68.9% |
| M2: + raw_form_diff | 0.7942 | 0.7836 | 68.9% |
| M3: + adj_form_diff | 0.7941 | 0.7835 | 68.8% |
| M4a: rating_diff, abs_rating_diff, avg_rating | 0.7918 | 0.7837 | 68.8% |
| M4b: + smoothed draw rates | 0.7907 | 0.7820 | 68.8% |
| **M4c: + long_run_diff (pre-selected)** | 0.7897 | **0.7805** | 68.7% |
| M4d: + round | 0.7896 | 0.7807 | 68.7% |
| M5: boosting | 0.7787 | 0.7819 | 68.7% |

**M4c minus Elo baseline on test** (paired bootstrap, 2,000 resamples):
log loss −0.0045 [−0.0077, −0.0015]; accuracy −0.15 points [−0.31, −0.03].

- **The validation result held up.** M4c has the lowest test log loss of all
  models, and its gain over the baseline (−0.0045) is close to what val
  showed (−0.0055), with an interval excluding zero.
- **M4c's test accuracy is slightly worse than the Elo baseline's:** 68.69%
  vs 68.85%, a difference of −0.15 points (6 games out of 3,871) with a 95%
  interval of [−0.31, −0.03] that excludes zero. The log-loss gain is small
  (0.6%). No model beats "higher rated player wins" on accuracy by more than
  0.1 points. What M4c adds is better probabilities; its picks are, if
  anything, marginally worse.
- **No model predicts a draw, on test either.** M4c's confusion matrix: 329
  actual draws, all predicted as win (165) or loss (164).
- **Draw calibration is reasonable:** mean predicted 8.1% vs observed 8.5%;
  eight of ten bins within 1.8 points; the worst are +2.2 and −3.0 (one
  standard error is about 1.4 points per bin).
- **By round:** accuracy falls from 85% in round 1 to about 58–64% in rounds
  8–11 as Swiss pairing narrows the rating gaps. M4c has lower log loss than
  the baseline in 10 of 11 rounds (round 8 is the exception).
- **By rating gap:** M4c is better in every band; the largest gain is in the
  closest games (gap under 100: −0.026), which is also the smallest band
  (122 games) and the one where M4c's accuracy is worse (41.8% vs 46.7%, a
  difference of 6 games).
- **Boosting was worse than M4c on test** (0.7819 vs 0.7805) despite the best
  fit loss: consistent with preferring the simpler model.
- **Form again adds nothing** (M2, M3 within 0.0002 of M1).
- **Test was "easier" than val for every model** (about 0.78 vs 0.80),
  including the baselines. I first attributed this to more lopsided pairings;
  checked, and that explains only a small part of it. The rating-gap
  distributions are nearly the same in all three splits:

  | Rating gap | train | val | test |
  |---|---|---|---|
  | 0–99 | 3.5% | 3.5% | 3.2% |
  | 100–199 | 33.5% | 31.8% | 31.1% |
  | 200–299 | 35.6% | 37.5% | 38.5% |
  | 300–399 | 15.3% | 15.5% | 13.7% |
  | 400+ | 12.3% | 11.7% | 13.5% |
  | Mean gap | 255 | 256 | 260 |
  | Median gap | 229 | 227 | 234 |

  With the train-fitted Elo baseline, val scores 0.8045 and test 0.7859 (on
  games with ratings). Re-weighting val's per-band losses to test's band mix
  gives 0.8006, so the gap mix accounts for about 0.004 of the 0.019
  difference. The rest is that favourites simply won more often within the
  same bands on test (e.g. 200–299: 69.9% vs 67.4%; 400+: 84.9% vs 82.5%),
  which with two events per split is within what event-to-event variation
  could produce. Differences between periods are larger than differences
  between models.

### White's falling win share (49.1% train → 47.4% val → 46.5% test)

Neither rating gaps nor colour allocation explain it.

| | train | val | test |
|---|---|---|---|
| White win share, actual | 49.1% | 47.4% | 46.5% |
| White win share expected from ratings (train-fitted Elo) | 49.1% | 48.8% | 48.9% |
| Actual minus expected | 0.0 | −1.4 | −2.5 |
| Share of games where White is higher rated | 51.0% | 49.9% | 50.3% |
| Mean rating_diff (White − Black) | +4.5 | +0.1 | +2.4 |
| White win share when White is higher rated | 70.6% | 68.9% | 69.4% |
| White win share when White is lower rated | 26.7% | 26.0% | 23.2% |

- Colours and gaps are allocated almost identically in all three splits, so
  the ratings predict an essentially flat White win share (49.1 → 48.9).
- The actual share falls 2.5 points below that on test. With 3,871 games one
  standard error is about 0.8 points, so this is roughly a 3-standard-error
  shortfall on a game-level count (games are clustered in two events, so the
  real uncertainty is larger).
- Most of the test shortfall is in games where White is the lower-rated
  player (26.7% → 23.2%): fewer upsets by White.
- So it is a real residual, not a composition effect, and I don't have an
  explanation for it. It means the White-advantage term fitted on earlier
  data was slightly too generous for the test period (refitting on
  train + val already moved it from 37 to 35 rating points). Not
  investigated further, and nothing was changed in response.

## 11. Reproducibility

- `python3 run.py` runs prepare_data, baselines, features, the leakage tests,
  train and final_test in order from the committed CSVs, offline, and stops
  at the first failing step. The fetch scripts are separate and optional.
- `requirements.txt` pins exact versions (Python 3.9.6, macOS arm64).
- Verified: a fresh clone in a temporary directory with a new virtual
  environment installed from `requirements.txt` reproduces every file in
  `results/` byte for byte, figures included. (The first attempt differed in
  one line: `report.txt` printed an absolute path. It now prints `results/`.)
- Not verified: other operating systems or Python versions. The tables
  should match to the printed precision; the PNGs may not be byte-identical.
- `results/` is committed so the numbers can be read without running anything.

## Things I would do differently / open questions

- Drop or down-weight the first events as training rows (thin history) while
  still using them as history.
- Smooth `prior_draw_rate` toward the overall draw rate for small counts.
- Build form and draw-rate history from the player archives (all blitz games)
  rather than only Titled Tuesday games; the data is already being fetched.
