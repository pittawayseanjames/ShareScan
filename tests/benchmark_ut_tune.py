"""Synthetic scoring benchmark. Run from the ShareScan root."""
import concurrent.futures
import sys
import tempfile
import time
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / 'tests')]
    import pytest
    import ut_tune as t
    from test_ut_tune import project_db, options
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        project_db.__wrapped__(Path(tmp), mp)
        t.build(options(wks=4, threads=1))
        jobs = [(d, 'recovery_score', 1, t.TUNING_DB) for d in t.signal_window('2021-01-04', 4)]
        for label, executor in [('serial', None), ('threads-2', concurrent.futures.ThreadPoolExecutor),
                                ('processes-2', concurrent.futures.ProcessPoolExecutor)]:
            start = time.perf_counter()
            if executor is None:
                result = [t.compute_week(*job) for job in jobs]
            else:
                with executor(max_workers=2) as pool:
                    result = list(pool.map(t.compute_week, *zip(*jobs)))
            print(f'{label}: {time.perf_counter()-start:.3f}s for {len(result)} weeks')


if __name__ == '__main__':
    main()
