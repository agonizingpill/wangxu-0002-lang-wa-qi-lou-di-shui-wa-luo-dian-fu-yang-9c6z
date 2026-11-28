"""Street tickets are validated on the same envelope and excluded from signoff."""
import pytest

from core.errors import DomainError
from domain import field_checks
from domain.contracts import FieldReading

MODEL = {
    "training_limits": {
        "slope_deg": [10, 26],
        "rain_mm_h": [30, 90],
        "crosswind_m_s": [-2, 2],
    },
}
TRIAL = {"id": 7, "span_id": 1, "calibration_id": 3,
         "rain_mm_h": 90, "crosswind_m_s": 2, "status": "awaiting_field",
         "within_calibration_range": True}
SPAN = {"pedestrian_line_mm": 1055, "clearance_mm": 125}  # limit 930


class ScriptedConn:
    """Returns queued fetchone results and remembers every executed statement."""

    def __init__(self, fetchone_results):
        self._results = list(fetchone_results)
        self.calls = []

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        result = self._results.pop(0)
        return result


class Result:
    def __init__(self, row):
        self._row = row

    def fetchone(self):
        return self._row


def _ticket(**over):
    base = {"field_ticket": "TK-001", "measured_from_wall_mm": 802.0,
            "rain_mm_h": 90.0, "crosswind_m_s": 2.0}
    base.update(over)
    return FieldReading(**base)


def _patch_open_trial(monkeypatch, selected=TRIAL):
    monkeypatch.setattr(field_checks, "_open_trial", lambda conn, tid: (SPAN, selected))
    monkeypatch.setattr(field_checks, "calibration",
                        lambda conn, cid: {"model": MODEL})


def test_range_verdict_marks_only_axes_present_on_a_ticket(monkeypatch):
    _patch_open_trial(monkeypatch)
    counts, reason = field_checks._range_verdict(object(), TRIAL, _ticket())
    assert counts is True and reason is None

    counts, reason = field_checks._range_verdict(
        object(), TRIAL, _ticket(field_ticket="TK-002", rain_mm_h=120.0)
    )
    assert counts is False and "rain_mm_h" in reason


def test_observe_archives_in_range_ticket_with_full_signoff_weight(monkeypatch):
    _patch_open_trial(monkeypatch)
    saved = {}
    conn = ScriptedConn([Result(saved), Result({"status": "awaiting_field"})])

    outcome = field_checks.observe(conn, 7, _ticket(), user_id=11)

    insert_sql, params = conn.calls[0]
    assert "field_readings" in insert_sql
    assert params["counts"] is True and params["exclusion"] is None
    assert outcome["trial_status"] == "awaiting_field"
    # The protected-line check did not run because 802 <= 930.
    assert len(conn.calls) == 1


def test_observe_keeps_out_of_range_ticket_on_file_but_strips_its_weight(monkeypatch):
    _patch_open_trial(monkeypatch)
    conn = ScriptedConn([Result({"id": 1}), Result({"status": "awaiting_field"})])

    outcome = field_checks.observe(
        conn, 7, _ticket(field_ticket="TK-009", rain_mm_h=95.0), user_id=11
    )

    _sql, params = conn.calls[0]
    assert params["counts"] is False
    assert "rain_mm_h" in params["exclusion"]
    assert outcome["reading"]["id"] == 1  # ticket is still archived and returned


def test_weather_reproduction_tolerance_is_checked_before_archiving(monkeypatch):
    _patch_open_trial(monkeypatch)
    conn = ScriptedConn([])
    with pytest.raises(DomainError, match="rainfall within 8"):
        field_checks.observe(conn, 7, _ticket(rain_mm_h=110.0), user_id=11)
    with pytest.raises(DomainError, match="crosswind within 1"):
        field_checks.observe(conn, 7, _ticket(crosswind_m_s=-4.0), user_id=11)
    assert conn.calls == []


def test_measured_point_past_the_protection_line_moves_the_trial_to_retest(monkeypatch):
    _patch_open_trial(monkeypatch)
    conn = ScriptedConn([Result({"id": 2}), Result({"status": "retest_required"})])

    outcome = field_checks.observe(
        conn, 7, _ticket(field_ticket="TK-010", measured_from_wall_mm=951.0), user_id=11
    )

    assert outcome["trial_status"] == "retest_required"
    update_sql, _params = conn.calls[1]
    assert "protected strip" in update_sql


def test_sign_accepts_two_independent_in_range_tickets(monkeypatch):
    _patch_open_trial(monkeypatch)
    measurements = [
        {"field_ticket": "TK-001", "observed_by": 11, "counts_for_signoff": True},
        {"field_ticket": "TK-002", "observed_by": 12, "counts_for_signoff": True},
    ]
    monkeypatch.setattr(field_checks, "readings", lambda conn, tid: measurements)
    conn = ScriptedConn([Result({"id": 7, "status": "signed"})])

    signed = field_checks.sign(conn, 7, reviewer=99)

    assert signed["status"] == "signed"
    sql, params = conn.calls[0]
    assert params == (99, 7) and "signed" in sql


def test_sign_rejects_when_tickets_are_out_of_range_or_measured_by_reviewer(monkeypatch):
    _patch_open_trial(monkeypatch)
    measurements = [
        {"field_ticket": "TK-BAD", "observed_by": 11, "counts_for_signoff": False,
         "exclusion_reason": "envelope"},
        {"field_ticket": "TK-OWN", "observed_by": 99, "counts_for_signoff": True},
    ]
    monkeypatch.setattr(field_checks, "readings", lambda conn, tid: measurements)

    with pytest.raises(DomainError) as exc:
        field_checks.sign(ScriptedConn([]), 7, reviewer=99)
    assert "TK-BAD" in exc.value.detail


def test_sign_needs_two_eligible_tickets_not_just_two_archived_rows(monkeypatch):
    _patch_open_trial(monkeypatch)
    measurements = [
        {"field_ticket": "TK-001", "observed_by": 11, "counts_for_signoff": True},
        {"field_ticket": "TK-BAD", "observed_by": 12, "counts_for_signoff": False,
         "exclusion_reason": "envelope"},
    ]
    monkeypatch.setattr(field_checks, "readings", lambda conn, tid: measurements)
    with pytest.raises(DomainError, match="two separate in-range field tickets"):
        field_checks.sign(ScriptedConn([]), 7, reviewer=99)


def test_legacy_trial_with_null_range_flag_keeps_the_old_signoff_path(monkeypatch):
    # Rows written before range tracking existed carry NULL; only an explicit
    # False disqualifies a trial.
    selected = {**TRIAL, "within_calibration_range": None}
    _patch_open_trial(monkeypatch, selected=selected)
    monkeypatch.setattr(field_checks, "readings", lambda conn, tid: [
        {"field_ticket": "TK-001", "observed_by": 11, "counts_for_signoff": True},
        {"field_ticket": "TK-002", "observed_by": 12, "counts_for_signoff": True},
    ])
    conn = ScriptedConn([Result({"id": 7, "status": "signed"})])
    assert field_checks.sign(conn, 7, reviewer=99)["status"] == "signed"


def test_sign_refuses_an_out_of_range_trial_even_with_good_tickets(monkeypatch):
    selected = {**TRIAL, "within_calibration_range": False}
    _patch_open_trial(monkeypatch, selected=selected)
    monkeypatch.setattr(field_checks, "readings", lambda conn, tid: [
        {"field_ticket": "TK-001", "observed_by": 11, "counts_for_signoff": True},
        {"field_ticket": "TK-002", "observed_by": 12, "counts_for_signoff": True},
    ])
    with pytest.raises(DomainError, match="re-sample within the calibration envelope"):
        field_checks.sign(ScriptedConn([]), 7, reviewer=99)
