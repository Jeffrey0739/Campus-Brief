"""Local checklist history. Each generation owns one durable database row."""
import json
import os
import sqlite3
from contextlib import contextmanager, closing
from datetime import datetime, timezone
from pathlib import Path


@contextmanager
def database():
    path = Path(os.environ.get("CAMPUS_BRIEF_DB") or Path(__file__).parent / "data" / "history.sqlite3")
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=5)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT NOT NULL,
            mode TEXT NOT NULL, title TEXT NOT NULL, source TEXT NOT NULL,
            report TEXT NOT NULL, edits TEXT NOT NULL DEFAULT '[]'
        )""")
        yield db


def save_record(mode, source, report):
    title = report["Event title"][0][0] or source.strip().splitlines()[0][:100]
    with database() as db:
        return db.execute("INSERT INTO records(created,mode,title,source,report) VALUES (?,?,?,?,?)",
                          (datetime.now(timezone.utc).isoformat(), mode, title, source,
                           json.dumps(report, ensure_ascii=False))).lastrowid


def list_records():
    with database() as db:
        return db.execute("SELECT id,created,mode,title FROM records ORDER BY id DESC").fetchall()


def get_record(record_id):
    with database() as db:
        return db.execute("SELECT * FROM records WHERE id=?", (record_id,)).fetchone()


def save_edits(record_id, changes):
    entries = [[field, index, value] for (field, index), value in changes.items()]
    with database() as db:
        return db.execute("UPDATE records SET edits=? WHERE id=?",
                          (json.dumps(entries, ensure_ascii=False), record_id)).rowcount == 1


def delete_record(record_id):
    with database() as db:
        db.execute("DELETE FROM records WHERE id=?", (record_id,))
