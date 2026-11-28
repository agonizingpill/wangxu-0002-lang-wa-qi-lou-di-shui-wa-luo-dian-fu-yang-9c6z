"""GET /fittings/{id} must reveal which archived tickets carry no signoff weight."""
from contextlib import contextmanager

from domain import arcade_routes


def test_fitting_payload_lists_excluded_tickets_with_reasons(monkeypatch):
    trial = {"id": 7, "span_id": 1}
    span = {"id": 1, "span_code": "ENNING-29B"}
    readings = [
        {"id": 1, "field_ticket": "TK-OK", "counts_for_signoff": True, "exclusion_reason": None},
        {"id": 2, "field_ticket": "TK-RANGE", "counts_for_signoff": False,
         "exclusion_reason": "Field ticket leaves the calibration envelope (rain_mm_h 30..90)"},
        {"id": 3, "field_ticket": "TK-RANGE2", "counts_for_signoff": False,
         "exclusion_reason": "Field ticket leaves the calibration envelope (crosswind_m_s -2..2)"},
    ]
    monkeypatch.setattr(arcade_routes.arcade_book, "trial", lambda conn, tid: trial)
    monkeypatch.setattr(arcade_routes.arcade_book, "span", lambda conn, sid: span)
    monkeypatch.setattr(arcade_routes.field_checks, "readings", lambda conn, tid: readings)

    @contextmanager
    def fake_transaction():
        yield object()

    monkeypatch.setattr(arcade_routes, "transaction", fake_transaction)

    payload = arcade_routes.get_fitting(7)

    assert payload["fitting"] == trial
    assert payload["span"] == span
    assert [item["field_ticket"] for item in payload["excluded_tickets"]] == [
        "TK-RANGE", "TK-RANGE2",
    ]
    assert "rain_mm_h" in payload["excluded_tickets"][0]["exclusion_reason"]
    # The full ledger still carries every ticket, including the excluded ones.
    assert len(payload["readings"]) == 3
