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

## Tuning-side manifest and approved sync (ut_promote.py)

`ut_promote.py` reads the best gated candidates from `database/tuning_datalayer.sqlite`
(optional `--tuning-db`, `--run-id`) or from a JSON report with `--from-json <path>`.
It applies the same gates as the reports: provenance-matched baseline (same
`config_hash` and `--fake` mode), fold coverage, missing_rate floor, `hit_bound == False`,
quarantine (`Rel_Mom_60`, `Range_Pos_252`) and clean FAKEDATA. Ranking tie-breakers are
mean lift, then fold coverage, then lower missing_rate, then hash. It writes
`promotion_manifest.json` and records an audit row in `tune_promotions`.

```powershell
python ut_promote.py --tuning-db database/tuning_datalayer.sqlite --run-id RUN_ID
python ut_promote.py --from-json v2_summary/run_report.json
```

Sync is separate and needs explicit approval:

```powershell
python ut_promote.py --sync --approve --dry-run
python ut_promote.py --sync --approve --target-db database/datalayer.sqlite --backups-dir backups
```

- Without `--approve` the sync exits non-zero and writes nothing.
- `database/datalayer_frozen.sqlite` is always rejected as a sync target.
- `database/datalayer.sqlite` is backed up to `backups/pre_sync_<utc>_datalayer.sqlite`
  before writing.
- Updates go through `dl_params.py` as a versioned draft -> saved -> default set with
  `source_run_id`, `manifest_hash` and `applied_utc` provenance. Bars, tickers,
  indicator_state and scan_snapshots are never changed. Invalid type, bounds or ordering
  fails loudly with a non-zero exit and rolls back the transaction.

### Rollback

Restore the pre-sync backup (requires `--approve`):

```powershell
python ut_promote.py --rollback-from backups/pre_sync_<utc>_datalayer.sqlite --approve
```

Or select the previous saved profile version again with the `dl_params.py` workflow.

## Manual decision ledger

Add one row only after a person reviews the manifest. Keep the current profile unchanged
unless a row records a clear `PROMOTE` decision.

| Date (UTC) | Test | Candidate hash | Params | Score | Reviewer | Decision | Notes |
|---|---|---|---|---|---|---|---|
| _(none yet)_ | | | | | | | |
