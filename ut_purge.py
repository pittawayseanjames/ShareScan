"""Preview automatic bar retention. This command never deletes data."""
import sqlite3
from pathlib import Path

import dl_db
import dl_retention
from ut_cli import HelpParser


def main(argv=None):
    parser = HelpParser(description="Preview automatic bar purging (read-only).", examples="  python ut_purge.py --db database/datalayer.sqlite")
    parser.add_argument("--db", default=dl_db.DEFAULT_DB)
    args = parser.parse_args(argv)
    path = Path(args.db).resolve()
    if not path.is_file():
        parser.error(f"Database not found: {path}")
    conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        items = dl_retention.plan(conn)
        if not items:
            print("Purging disabled for both intervals.")
        for item in items:
            print(f"{item['interval']}: limit {item['limit']} days, "
                  f"{item['rows']} live bar(s) before {item['cutoff']}")
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
