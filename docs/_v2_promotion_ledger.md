# V2 Promotion Ledger (manual)

No V2 sweep promotes a parameter by itself. A promotion needs a reviewed manifest and a
manual decision recorded in this ledger.

## Building the manifest

`tools/promote_v2_params.py` reads `v2_summary/<test>_topx.json` and writes
`v2_summary/promotion_manifest.json`. It copies the score, peak score, stage, bounds and
cumulative trial count from each summary (score carry-forward), so a reviewer does not need
to re-run the sweep. It never saves or changes a profile and never opens a database.

```powershell
python tools/promote_v2_params.py --summary-dir v2_summary
```

Every summary test gets one entry with a status and a reason:

- `eligible` - scored, `hit_bound` is False, and the test is not quarantined.
- `blocked_hit_bound` - the best row sits on a window bound (`hit_bound` is True). Do not promote.
- `blocked_unscored` - the best row has no finite score.
- `quarantined` - the test is on the quarantine list.
- `blocked_unreadable` - the summary file could not be read.

## Always quarantined

These tests stay quarantined until the open issue is closed and this note is updated:

- `Rel_Mom_60` - benchmark / missingness drift is open. Re-run the real post_2010 sweep
  before any promotion.
- `Range_Pos_252` - raw direction handling is open. Close the direction review before any
  promotion.

## Manual decision ledger

Add one row only after a person reviews the manifest. Keep the current profile unchanged
unless a row records a clear `PROMOTE` decision.

| Date (UTC) | Test | Candidate hash | Params | Score | Reviewer | Decision | Notes |
|---|---|---|---|---|---|---|---|
| _(none yet)_ | | | | | | | |
