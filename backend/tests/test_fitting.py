"""Trial proposal: an out-of-envelope combined point is archived, not refused."""
import pytest

from core.errors import DomainError
from domain import fitting
from domain.contracts import SpanCandidate

MODEL = {
    "training_limits": {
        "slope_deg": [10, 26],
        "rain_mm_h": [30, 90],
        "crosswind_m_s": [-2, 2],
    },
    "centers": [18.0, 60.0, 0.0, 1080.0],
    "scales": [6.0, 24.0, 1.6, 500.0],
    "coefficients": [40.0, 30.0, 12.0, 8.0],
    "intercept_mm": 500.0,
    "holdout_p90_absolute_error_mm": 20,
}
SMALL_MODEL = {**MODEL, "coefficients": [0.0, 0.0, 0.0, 0.0], "intercept_mm": 10.0}

SPAN = {"id": 1, "pedestrian_line_mm": 1055, "clearance_mm": 125, "lip_projection_mm": 565}
# Protection limit = 1055 - 125 = 930 mm.


class FakeArcadeBook:
    def __init__(self, previous=None):
        self.previous = previous
        self.trials = []
        self.out_of_range = []

    def span(self, conn, span_id, lock=False):
        return SPAN

    def latest_trial(self, conn, span_id):
        return self.previous

    def insert_trial(self, conn, span_id, revision, form, predicted, upper, rejection, **kw):
        self.trials.append((form, predicted, upper, rejection, kw))
        return {"id": 100 + revision, "status": "retest_required" if rejection else "awaiting_field", **kw}

    def insert_out_of_range_trial(self, conn, span_id, revision, form, reason):
        self.out_of_range.append((form, reason))
        return {"id": 100 + revision, "status": "retest_required", "range_rejection": reason}


def _evaluate(monkeypatch, book, model, form, job_status="succeeded"):
    monkeypatch.setattr(fitting, "arcade_book", book)
    monkeypatch.setattr(fitting, "calibration", lambda conn, cid: {"model": model, "job_status": job_status})
    return fitting.evaluate(object(), 1, form)


def test_out_of_range_combined_point_is_archived_for_resampling(monkeypatch):
    book = FakeArcadeBook()
    form = SpanCandidate(calibration_id=1, slope_deg=30, rain_mm_h=120, crosswind_m_s=5)
    result = _evaluate(monkeypatch, book, MODEL, form)

    assert result["status"] == "retest_required"
    assert len(book.out_of_range) == 1
    archived_form, reason = book.out_of_range[0]
    assert archived_form is form
    # Every offending axis is named on the archived revision.
    for axis in ("slope_deg", "rain_mm_h", "crosswind_m_s"):
        assert axis in reason
    # No prediction was produced and no ordinary trial row was written.
    assert book.trials == []


def test_in_range_point_breaching_protection_line_is_a_retest(monkeypatch):
    book = FakeArcadeBook()
    form = SpanCandidate(calibration_id=1, slope_deg=26, rain_mm_h=90, crosswind_m_s=2)
    result = _evaluate(monkeypatch, book, MODEL, form)

    assert result["status"] == "retest_required"
    assert len(book.trials) == 1
    _form, predicted, upper, rejection, kw = book.trials[0]
    assert upper > 930 and predicted > 930
    assert "protected strip" in rejection
    # The normal prediction path carries no range flags; only the envelope
    # escape path goes through insert_out_of_range_trial.
    assert kw == {}
    assert book.out_of_range == []


def test_in_range_point_inside_protection_line_awaits_field_tickets(monkeypatch):
    book = FakeArcadeBook()
    form = SpanCandidate(calibration_id=1, slope_deg=16, rain_mm_h=52, crosswind_m_s=0)
    result = _evaluate(monkeypatch, book, SMALL_MODEL, form)

    assert result["status"] == "awaiting_field"
    _form, predicted, upper, rejection, _kw = book.trials[0]
    assert rejection is None and upper <= 930


def test_signed_ledger_and_open_field_trial_block_new_proposals(monkeypatch):
    blocked = ("A signed arcade span has closed its fitting ledger",
               "Record the current field trial before proposing another angle")
    for status, message in zip(("signed", "awaiting_field"), blocked, strict=True):
        book = FakeArcadeBook(previous={"revision": 2, "status": status})
        form = SpanCandidate(calibration_id=1, slope_deg=16, rain_mm_h=52, crosswind_m_s=0)
        with pytest.raises(DomainError, match=message):
            _evaluate(monkeypatch, book, MODEL, form)


def test_unfinished_calibration_cannot_back_a_trial(monkeypatch):
    book = FakeArcadeBook()
    form = SpanCandidate(calibration_id=1, slope_deg=16, rain_mm_h=52, crosswind_m_s=0)
    with pytest.raises(DomainError, match="completed tile calibration"):
        _evaluate(monkeypatch, book, MODEL, form, job_status="queued")
    assert book.trials == [] and book.out_of_range == []
