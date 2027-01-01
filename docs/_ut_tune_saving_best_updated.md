# Historical parameter tuning (`ut_tune.py --segments`)

Historical segments are exploratory parameter searches over data ending no later than
31 December 2018. By default they only write a JSON report. Two flags can save a new profile:

- `--auto-save-as NAME` requires a confirmation period (`--train-years`, with or without
  `--confirm-years`). It saves one combined profile containing only confirmed improvements.
- `--save-best-as NAME` is only for runs without `--train-years` and `--confirm-years`.
  It saves a provisional profile containing the selection winners that beat the current value
  by more than the bootstrap standard error.

You cannot use both flags in one run. A saved profile is never made the default, and the frozen
source database is never changed.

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

Run 1 — 1975–1977
python ut_tune.py --segments --all-params --start-year 1975 --end-year 1977 --step-pct 30 --step-count 30 --threads 4 --output reports/early_history_1975_1977_coarse.json --save-best-as COARSE_1975


Run 2 — 1978–1980
python ut_tune.py --segments --all-params --set-name COARSE_1975 --set-version 1 --start-year 1978 --end-year 1980 --step-pct 25 --step-count 15 --threads 4 --output reports/early_history_1978_1980_coarse.json --save-best-as COARSE_1980


Run 3 — 1981–1984
python ut_tune.py --segments --all-params --set-name COARSE_1980 --set-version 1 --start-year 1981 --end-year 1984 --step-pct 17 --step-count 10 --threads 4 --output reports/early_history_1981_1984_coarse.json --save-best-as COARSE_1984


Run 4 — 1985–1990
python ut_tune.py --segments --all-params --set-name COARSE_1984 --set-version 1 --start-year 1985 --end-year 1990 --step-pct 10 --step-count 10 --threads 4 --output reports/early_history_1985_1990_coarse.json --save-best-as COARSE_1990


Carry-forward sequence

Original baseline

COARSE_1975

COARSE_1980

COARSE_1984

COARSE_1990


Each stage starts from the previous profile and saves a new one. The original baseline remains untouched.

Important: Before running, verify that your installed version accepts --save-best-as with a profile name, as shown above.


This tests up to seven candidates per eligible parameter. `--all-params` means each eligible
parameter is varied independently; it does not test every combination. All other parameters
remain at their starting profile values.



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

### Save provisionally from an exploratory `--segments` run

Use `--save-best-as` only for a run without `--train-years` and `--confirm-years`. This run has
no confirmation period. The flag saves a new provisional profile with the selection winners
that passed the selection gate (mean selection delta greater than its bootstrap standard
error). If several fold winners qualify for one parameter, it keeps the value with the highest
mean selection delta. If nothing qualifies, no profile is created. The supplied profile name
must be new.

The report records the result in `best_saved_profile` and marks the saved values as
provisional. These values are not confirmed on a separate period. To keep settings that did not
qualify, and to carry the results into the next stage, use `--auto-save-as` with a confirmation
period as shown below instead.

Do not add `--train-years` or `--confirm-years` when you use `--save-best-as`; the command
returns an error in that case. Do not use both save flags in one run.

### Automatically carry confirmed improvements from `--segments`

This is the main historical tuning workflow. Add `--auto-save-as` to have the run create one
new profile for the next run. The starting profile is never changed and the frozen historical
source database is never written to.

```powershell
python ut_tune.py --segments --all-params --start-year 1975 --end-year 1979 --train-years 3 --confirm-years 2 --step-pct 20 --step-count 3 --auto-save-as step_a_candidate --threads 4 --output reports/step_a_1975_1979.json
```

For each parameter, the command considers only fold winners that differ from the starting
value and have at least 16 confirmation observations with a positive `confirm_delta`. If a
parameter has more than one qualifying winner across folds, it keeps the value with the
highest mean confirmation delta. It then copies the starting profile and changes only those
accepted parameters. Parameters without a qualifying positive confirmation result are left
unchanged. If nothing qualifies, no profile is created.

The report records `auto_saved_profile` (or `null` when nothing qualified), plus the accepted
parameter values, their mean confirmation delta, and the number of qualifying folds. The
profile is saved in the writable tuning database as a new saved profile; it is not made the
default and does not alter the frozen source database. The supplied profile name must be new.

Use the saved profile for the next stage:

```powershell
python ut_tune.py --segments --all-params --set-name step_a_candidate --set-version 1 --start-year 1980 --end-year 1989 --train-years 6 --confirm-years 4 --step-pct 10 --step-count 3 --auto-save-as step_b_candidate --threads 4 --output reports/step_b_1980_1989.json
```

`--set-name` and `--set-version` select the starting profile; they do not import report values.
`--auto-save-as` performs the automatic carry-forward from the current run. Without that flag,
`--segments` remains report-only and no profile is saved.

Historical confirmation is still research evidence, not a guarantee of future performance. Review
the JSON report and accepted values before using a generated profile in later work.



#### Notes

Step 1 — Run the historical sweep
python ut_tune.py --segments --all-params --start-year 1975 --end-year 1979 --train-years 3 --confirm-years 2 --step-pct 20 --step-count 3 --threads 4 --output reports/early_history_1975_1979_coarse.json

Step 2 — Open the report
notepad reports/early_history_1975_1979_coarse.json
For each parameter, look at:
	Field	Meaning
	current	Original parameter value
	candidates	Values tested
	chosen	Best selection-period value
	selection	Selection-period performance
	confirm_delta	Confirmation-period improvement
	confirm_weeks	Number of confirmation observations
Choose values that look consistently good, rather than simply picking the largest improvement.
Ignore candidates with missing or negative confirmation results.

Step 3 — Import a manually selected value
Suppose you decide that p_mom20_win_n should be 125.
Use:
python ut_tune.py --search --param p_mom20_win_n --values 125 --save-as step_a_candidate --threads 4

What happens:
	1. Tests your selected value against the existing value.
	2. Checks the selection period.
	3. Checks independent confirmation.
	4. Saves a new profile if the selected value demonstrates positive confirmation improvement.
	5. Leaves the original profile unchanged.
Important: this is a fresh validation, not a blind import. If the value doesn't pass confirmation, it won't be saved.

Step 4 — Check the saved profile

python dl_params.py --list

Then:
python dl_params.py --show --profile step_a_candidate --version 1
Check that the parameter has the value you expected.

Step 5 — Use it for the next tuning run
For the next historical run, specify the new profile:
python ut_tune.py --segments --all-params --set-name step_a_candidate --set-version 1 --start-year 1980 --end-year 1989 --train-years 6 --confirm-years 4 --step-pct 10 --step-count 3 --threads 4 --output reports/step_b_1980_1989.json


Important limitation when saving multiple parameters
Currently, each --save-as operation creates a profile based on the original starting profile.

So if you independently save three winning parameters, you get three separate profiles, not one combined profile.

I'd eventually add a dedicated command such as:
python ut_tune.py --import-best --report reports/early_history_1975_1979_coarse.json --save-as step_a_candidate

That would let you manually review the JSON, mark the parameters you want to retain, and create one combined profile containing those values.

That would be a much cleaner Step A → review → import → Step B workflow.





Recommended tuning schedule
Stage	Step %	Step count	Values tested	Purpose
A – Broad	20%	4	9	Find promising regions
B – Medium	10%	3	7	Narrow the search
C – Fine	5%	3	7	Refine promising values
D – Final	2%	2	5	Check local stability
What this means in practice
Assuming a starting window of 100:
Stage A — Broad exploration
20% · 4 steps
20–180
20, 40, 60, 80, 100, 120, 140, 160, 180

Stage B — Medium exploration
10% · 3 steps
70–130
70, 80, 90, 100, 110, 120, 130

Stage C — Fine exploration
5% · 3 steps
85–115
85, 90, 95, 100, 105, 110, 115

These examples assume each stage is centred on the latest manually reviewed and accepted value, not automatically the original value.
My recommended commands
Step A — 1975–1979

python ut_tune.py --segments --all-params --start-year 1975 --end-year 1979 --train-years 3 --confirm-years 2 --step-pct 20 --step-count 4 --threads 4 --output reports/step_a_1975_1979.json
> python ut_tune.py --segments --all-params --start-year 1975 --end-year 1980 --step-pct 20 --step-count 12 --threads 4 --output reports/early_history_1975_1980_coarse.json








Step B — 1980–1989
python ut_tune.py --segments --all-params --start-year 1980 --end-year 1989 --train-years 6 --confirm-years 4 --step-pct 10 --step-count 3 --threads 4 --output reports/step_b_1980_1989.json


Step C — Fine refinement
python ut_tune.py --segments --all-params --start-year 1990 --end-year 1999 --train-years 6 --confirm-years 4 --step-pct 5 --step-count 3 --threads 4 --output reports/step_c_1990_1999.json




One important caution
Don't automatically reduce the step percentage at every stage.

If Step A identifies a promising value near the edge of the tested range, expand the search in that direction instead.

Also, --all-params tests parameters independently. It doesn't test every possible combination, so interactions between momentum, RSI and other indicators still need checking.

My preference: start with 20% / 4 steps. It's a good broad exploratory sweep, provided the parameter bounds don't truncate most of the candidates. I'm not a financial advisor; these are research-design recommendations, not investment recommendations.