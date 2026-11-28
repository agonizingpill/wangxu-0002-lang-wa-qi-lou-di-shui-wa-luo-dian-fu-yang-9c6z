"""A fit is always bound to the readings visible at request time.

New rig readings arriving later (for example while a worker job is queued or
after a worker restart) must never silently widen an existing calibration: the
sample cutoff is frozen on the calibration row and the worker re-reads only
rows up to that cutoff.
"""
import pytest

from core.errors import DomainError
from domain import calibrations


class Result:
    def __init__(self, row):
        self._row = row

    def fetchone(self):
        return self._row

    def fetchall(self):
        return self._row


class ScriptedConn:
    def __init__(self, results):
        self._results = list(results)
        self.calls = []

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        return self._results.pop(0)


def _patch_tile(monkeypatch):
    monkeypatch.setattr(calibrations, "tile", lambda conn, tile_id, lock=False: {"id": tile_id})


def test_request_fit_freezes_current_max_reading_id_into_the_job(monkeypatch):
    _patch_tile(monkeypatch)
    jobs = []
    monkeypatch.setattr(
        calibrations, "enqueue",
        lambda conn, kind, payload: jobs.append((kind, payload)) or {"id": 5},
    )
    conn = ScriptedConn([
        Result({"cutoff": 60, "readings": 30}),
        Result(None),
        Result(None),
        Result({"id": 9, "job_status": "queued"}),
    ])

    row = calibrations.request_fit(conn, tile_id=2, user_id=11)

    kind, payload = jobs[0]
    assert kind == calibrations.FIT
    assert payload == {"tile_id": 2, "sample_through_id": 60}
    # The calibration row itself pins the same cutoff.
    insert_sql, insert_params = conn.calls[2]
    assert "tile_calibrations" in insert_sql
    assert insert_params[:2] == (2, 60)
    assert row["job_status"] == "queued"


def test_an_existing_live_fit_is_returned_without_queuing_another_job(monkeypatch):
    _patch_tile(monkeypatch)
    calls = []
    monkeypatch.setattr(calibrations, "enqueue", lambda *a, **k: calls.append(1))
    conn = ScriptedConn([
        Result({"cutoff": 60, "readings": 30}),
        Result({"id": 9, "job_status": "succeeded"}),
    ])

    row = calibrations.request_fit(conn, tile_id=2, user_id=11)

    assert row["id"] == 9 and calls == []
    assert len(conn.calls) == 2  # no insert, no new job


def test_a_failed_job_is_requeued_but_keeps_the_original_cutoff(monkeypatch):
    _patch_tile(monkeypatch)
    payloads = []
    monkeypatch.setattr(
        calibrations, "enqueue",
        lambda conn, kind, payload: payloads.append(payload) or {"id": 8},
    )
    conn = ScriptedConn([
        Result({"cutoff": 60, "readings": 30}),
        Result({"id": 9, "job_status": "failed"}),
        Result(None),
        Result({"id": 9, "job_status": "queued"}),
    ])

    calibrations.request_fit(conn, tile_id=2, user_id=11)

    assert payloads == [{"tile_id": 2, "sample_through_id": 60}]


def test_fewer_than_twenty_readings_cannot_start_a_fit(monkeypatch):
    _patch_tile(monkeypatch)
    conn = ScriptedConn([Result({"cutoff": 19, "readings": 19})])
    with pytest.raises(DomainError, match="At least 20"):
        calibrations.request_fit(conn, tile_id=2, user_id=11)


def test_finish_fit_reads_only_rows_at_or_below_the_frozen_cutoff(monkeypatch):
    frozen_rows = [{"id": i, "slope_deg": 10, "rain_mm_h": 30,
                    "crosswind_m_s": 0, "landing_mm": 400.0} for i in range(1, 21)]
    captured = {}

    def fake_fit(rows):
        captured["rows"] = rows
        return {"training_limits": {}, "holdout_p90_absolute_error_mm": 5}

    monkeypatch.setattr(calibrations, "fit_curve", fake_fit)
    conn = ScriptedConn([
        Result(frozen_rows),
        Result({"id": 9}),
    ])

    outcome = calibrations.finish_fit(conn, tile_id=2, cutoff=60)

    select_sql, select_params = conn.calls[0]
    assert "id<=%s" in select_sql
    assert select_params == (2, 60)
    assert captured["rows"] is frozen_rows
    update_sql, update_params = conn.calls[1]
    assert "model IS NULL" in update_sql
    assert update_params[1:] == (2, 60)
    assert outcome == {"calibration_id": 9, "sample_through_id": 60,
                       "model": {"training_limits": {}, "holdout_p90_absolute_error_mm": 5}}


def test_finish_fit_refuses_to_overwrite_an_already_recorded_model(monkeypatch):
    monkeypatch.setattr(calibrations, "fit_curve", lambda rows: {"training_limits": {}})
    conn = ScriptedConn([Result([{"id": 1}]), Result(None)])
    with pytest.raises(DomainError, match="already been recorded"):
        calibrations.finish_fit(conn, tile_id=2, cutoff=60)
