# Historical parameter tuning (`ut_tune.py --segments`)

Historical segments are exploratory parameter searches over data ending no later than
31 December 2018. By default they only read the frozen source database and write a JSON
report. They never change the starting profile and never write to the production database.
Two flags can save a new profile in the tuning database:

- `--auto-save-as NAME` creates one new profile with the confirmed improvements, one value
  per parameter. It needs a confirmation period, so give `--train-years`.
- `--save-best-as NAME` is for exploratory runs without `--train-years` or `--confirm-years`.
  It saves provisional selection winners only.

Use one of the two, never both. A saved profile is a research result, not a promotion:
it is not made the default. Other parameters stay at the starting profile values.

## Candidate spacing and search width

- `--step-pct` sets the percentage distance between adjacent candidates.
- `--step-count` sets how many increments to test on **each side** of the current profile value.

The default `--step-count 2` gives five candidate positions: current minus two increments,
minus one increment, current, plus one increment, and plus two increments. For a current value
of 100 and `--step-pct 20`, candidates are 60, 80, 100, 120, and 140.

With `--step-count 3`, the same settings produce 40, 60, 80, 100, 120, 140, and 160.
The maximum distance from the starting value is `step-pct × step-count` percent, before
parameter bounds and integer rounding are applied.

Integer window candidates are rounded to integers. Duplicate values caused by rounding or
clamping to bounds are removed. Invalid candidates are excluded. The grid is limited to
25 candidates, so `--step-count` must be between 1 and 12.

`--step-count` does not change the historical date window or number of folds. Fold scheduling
is controlled by `--start-year`, `--end-year`, `--train-years`, and `--confirm-years`.

## Step A — broad early-history exploration

Run all eligible parameters independently against the same starting profile:

```powershell
python ut_tune.py --segments --all-params --start-year 1975 --end-year 1979 --train-years 3 --confirm-years 2 --step-pct 20 --step-count 3 --threads 4 --output reports/early_history_1975_1979_coarse.json
```

This tests up to seven candidates per eligible parameter. `--all-params` means each eligible
parameter is varied independently; it does not test every combination. All other parameters
remain at their starting profile values.

Use 20% spacing and three steps either side for a broad first look when runtime and parameter
bounds allow it. Reduce `--step-count` or `--step-pct` if the grid is unnecessarily wide.
For integer windows, inspect the actual candidates because rounding can make spacing uneven.

## Step B — narrower follow-up

After reviewing Step A, repeat with a smaller percentage step. Keep the same starting profile
unless you deliberately select and identify a different profile:

```powershell
python ut_tune.py --segments --all-params --start-year 1980 --end-year 1989 --train-years 6 --confirm-years 4 --step-pct 10 --step-count 3 --threads 4 --output reports/early_history_1980_1989_refine.json
```

This gives up to seven candidates per eligible parameter at 10% spacing. A later fine
exploration can use `--step-pct 5 --step-count 2`. Do not automatically treat a historical
winner as a production improvement; review confirmation results, coverage, neighbouring
values, and the baseline.

## Isolating one parameter

Use `--param` only when intentionally studying one parameter or a short list:

```powershell
python ut_tune.py --segments --param p_mom20_win_n --start-year 1975 --end-year 1979 --train-years 3 --confirm-years 2 --step-pct 20 --step-count 3 --threads 4 --output reports/mom20_window_1975_1979.json
```

`p_mom20_win_n` is the scanner's 20-period momentum window parameter. `--param` restricts
the run to that parameter. For a broad sweep, use `--all-params`.

## Data and fold checks

- Years must be valid, ordered, and end by 2018.
- At least one daily bar must exist in the requested period; otherwise the run exits with
  an error before tuning starts and does not write a report.
- Actual daily-bar coverage within the requested years is reported.
- Each fold has `--train-years` selection years followed by `--confirm-years` confirmation
  years. Folds advance by the confirmation period.
- A complete fold must fit within the requested end year.
- Indicator warm-up data may precede selection; the full 39-bar outcome must be available
  after each signal date.
- Selection and confirmation are evaluated separately. Confirmation does not select candidates.
- At least 16 common selection weeks are required to choose a value; confirmation results
  require at least 16 weeks to be reported.

## Suggested progression

| Stage | `--step-pct` | `--step-count` | Intent |
|---|---:|---:|---|
| A: broad | 20 | 3 | Explore a wider area |
| B: narrower | 10 | 3 | Examine promising regions |
| C: fine | 5 | 2 | Refine a reviewed region |

These are suggestions, not mandatory settings. Percentage spacing is relative to the starting
value (with special scales for zero-valued thresholds/weights); bounds and integer rounding
affect the final candidate list.


## Saving Best Params

A tuning result is not automatically promoted. Save only a parameter value that is selected as
the best candidate **and** demonstrates a positive improvement on the independent confirmation
period. If the selected value is the existing value, confirmation data is insufficient, or the
confirmation result is zero/negative, do not save anything. Keep the current profile unchanged.

### Save one confirmed parameter from the standard search

Use `--save-as` with a single-parameter `--search` run. The new profile is copied from the
starting profile, and only the selected parameter is changed:

```powershell
python ut_tune.py --search --param p_mom20_win_n --step-pct 10 --step-count 3 --save-as step_b_mom20_candidate --threads 4
```

The command:
- evaluates the candidate grid against the starting profile;
- selects the best candidate using the search's selection-period rule;
- checks that selected value against the separate confirmation period;
- creates a new profile only when the selected value is different from the current value and
  `confirm_delta` is positive;
- copies the starting profile and changes only the parameter named by `--param`;
- leaves the starting profile unchanged.

`--save-as` must be a new profile name. The saved profile is reported in the JSON result,
including its name and version. If there is no confirmed improvement, the command reports an
error and does not create a profile.

Do not use `--save-as` with a multi-parameter `--search` sweep: the multi-parameter sweep is
exploratory and deliberately does not combine independent winners into a profile. Run a
single-parameter search for each parameter you want to save. Each saved profile is based on
the starting profile, so separate runs produce separate candidate profiles; they do not
silently accumulate changes from earlier runs.

### Saving results from `--segments`

Without a save flag, `--segments` writes a JSON report only and saves no profile. The report's
`chosen` value is the best selection-period candidate; the report also records
`confirm_delta` when enough confirmation weeks are available.

**`--auto-save-as NAME` with `--train-years`** (the main historical workflow): the run pools
the fold winners for each parameter. It accepts only a value that differs from the starting
value and has at least 16 confirmation weeks with a positive `confirm_delta`. If a parameter
has more than one qualifying winner, it keeps the value with the highest mean confirmation
delta. It copies the starting profile and changes only the accepted parameters. Parameters
without a positive confirmation result stay unchanged. If nothing qualifies, no profile is
created. The name must be new. Saving is allowed only in the tuning database. The report
records `auto_saved_profile` (`null` when nothing qualified), the accepted values, their mean
confirmation delta and the number of qualifying folds.

```powershell
python ut_tune.py --segments --all-params --start-year 1975 --end-year 1979 --train-years 3 --confirm-years 2 --step-pct 20 --step-count 3 --auto-save-as step_a_candidate --threads 4 --output reports/step_a_1975_1979.json
```

Then use the saved profile for the next stage:

```powershell
python ut_tune.py --segments --all-params --set-name step_a_candidate --set-version 1 --start-year 1980 --end-year 1989 --train-years 6 --confirm-years 4 --step-pct 10 --step-count 3 --auto-save-as step_b_candidate --threads 4 --output reports/step_b_1980_1989.json
```

**`--save-best-as NAME` without `--train-years` or `--confirm-years`**: the run saves the best
selection-period value per parameter only when its mean selection delta is greater than its
bootstrap standard error. The saved profile is marked as provisional and has no confirmation
result. If nothing is eligible, no profile is created. The name must be new. The report records
`best_saved_profile`.

```powershell
python ut_tune.py --segments --all-params --start-year 1975 --end-year 1979 --step-pct 30 --step-count 30 --threads 4 --output reports/early_history_1975_1979_coarse.json --save-best-as COARSE_1975
```

For a historical run that is worse than the current value, or whose confirmation result is
missing, zero, or negative, there is nothing to carry forward: use the existing profile
unchanged. To validate one chosen value on its own, run a single-parameter `--search` with
`--save-as` as shown above.
