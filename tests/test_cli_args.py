import sqlite3
from contextlib import closing

import pytest

from ut_cli import HelpParser
import ut_setting


def test_setting_named_options_only(tmp_path):
    db = tmp_path / "settings.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE settings(name TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO settings VALUES ('request_delay_s', '1')")
        conn.commit()
    assert ut_setting.main(["--set", "--name", "request_delay_s", "--value", "0.2",
                            "--db", str(db), "--apply"]) == 0
    with pytest.raises(SystemExit) as exc:
        ut_setting.main(["set", "request_delay_s", "0.3", "--db", str(db), "--apply"])
    assert exc.value.code == 2
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT value FROM settings").fetchone()[0] == "0.2"
    assert not (tmp_path / "backups").exists()


def test_missing_setting_value_shows_help(capsys):
    with pytest.raises(SystemExit) as exc:
        ut_setting.main(["--set", "--name", "request_delay_s"])
    assert exc.value.code == 2
    output = capsys.readouterr().err
    assert "Error:" in output and "usage:" in output


@pytest.mark.parametrize("args", [["--date", "2023-02-30"], ["--threads", "0"],
                                   ["--ratio", "nan"], ["--unknown"]])
def test_invalid_arguments_show_help(args, capsys):
    parser = HelpParser()
    parser.add_argument("--date")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--ratio", type=float)
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(args)
    assert exc.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_help_includes_common_examples(capsys):
    parser = HelpParser(prog="sample.py", examples="  python sample.py --run")
    parser.add_argument("--run", action="store_true")
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0
    output = capsys.readouterr().out
    assert "Examples:" in output
    assert "python sample.py --run" in output
