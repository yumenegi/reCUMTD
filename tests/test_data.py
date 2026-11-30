import sqlite3
from datetime import date

import pytest

from analysis import data, gtfs
from sim.calibrate import polling_gaps


def test_newest_snapshot_and_readonly_connection(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA", tmp_path)
    (tmp_path / "snapshots").mkdir()
    (tmp_path / "mtd.sqlite").touch()
    for name in ("mtd-20261112T000000Z.sqlite", "mtd-20261116T000000Z.sqlite"):
        with sqlite3.connect(tmp_path / "snapshots" / name) as c:
            c.execute("create table sample(value)")
    assert data.newest_snapshot().name == "mtd-20261116T000000Z.sqlite"
    with (
        data.connect(data.newest_snapshot()) as conn,
        pytest.raises(sqlite3.OperationalError, match="readonly"),
    ):
        conn.execute("insert into sample values (1)")


def test_collection_errors_extend_through_recovery():
    assert polling_gaps(
        [(0, None), (10, "error"), (20, "error"), (30, None), (40, None), (200, None)]
    ) == [(0, 30), (40, 200)]


def test_service_exceptions_and_after_midnight_times():
    g = object.__new__(gtfs.Gtfs)
    g.calendar = [
        {
            "service_id": "normal",
            "start_date": "20260101",
            "end_date": "20261231",
            "thursday": "1",
        }
    ]
    g.calendar_dates = [
        {"service_id": "normal", "date": "20261126", "exception_type": "2"},
        {"service_id": "special", "date": "20261126", "exception_type": "1"},
    ]
    assert g.active_services(date(2026, 11, 26)) == {"special"}
    assert gtfs.hms("25:05:00") == 25 * 3600 + 300
