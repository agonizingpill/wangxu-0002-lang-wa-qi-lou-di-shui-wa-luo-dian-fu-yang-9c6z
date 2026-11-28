"""Collect independent on-site tape measurements and certify a passing revision."""
from core.errors import DomainError
from domain import arcade_book
from domain.calibrations import calibration
from domain.drip_curve import out_of_range_fields
from domain.fitting import limit_mm


def readings(conn, trial_id):
    return conn.execute(
        "SELECT * FROM field_readings WHERE span_trial_id=%s ORDER BY id", (trial_id,)
    ).fetchall()


def _open_trial(conn, trial_id):
    stub = arcade_book.trial(conn, trial_id)
    span = arcade_book.span(conn, stub["span_id"], lock=True)
    selected = arcade_book.trial(conn, trial_id, lock=True)
    if selected["status"] != "awaiting_field":
        raise DomainError(409, "Only the active field trial accepts observations or signoff")
    return span, selected


def _range_verdict(conn, selected, form):
    """Validate a ticket against the same envelope that governs the trial.

    Returns (counts_for_signoff, exclusion_reason). A ticket outside the
    calibration training limits is kept on file but can never sign the ledger.
    """
    model = calibration(conn, selected["calibration_id"])["model"]
    outside = out_of_range_fields(model, form.model_dump())
    if not outside:
        return True, None
    limits = model["training_limits"]
    spans = ", ".join(f"{field} {limits[field][0]}..{limits[field][1]}" for field in outside)
    return False, f"Field ticket leaves the calibration envelope ({spans}); archived without signoff weight"


def observe(conn, trial_id, form, user_id):
    span, selected = _open_trial(conn, trial_id)
    if abs(form.rain_mm_h - selected["rain_mm_h"]) > 8:
        raise DomainError(409, "Reproduce the calibration rainfall within 8 mm/h")
    if abs(form.crosswind_m_s - selected["crosswind_m_s"]) > 1:
        raise DomainError(409, "Reproduce the calibration crosswind within 1 m/s")
    counts, exclusion = _range_verdict(conn, selected, form)
    reading = conn.execute(
        """
        INSERT INTO field_readings
            (span_trial_id,field_ticket,measured_from_wall_mm,rain_mm_h,crosswind_m_s,observed_by,
             counts_for_signoff,exclusion_reason)
        VALUES (%(trial_id)s,%(field_ticket)s,%(measured_from_wall_mm)s,%(rain_mm_h)s,
                %(crosswind_m_s)s,%(user_id)s,%(counts)s,%(exclusion)s) RETURNING *
        """,
        {**form.model_dump(), "trial_id": trial_id, "user_id": user_id,
         "counts": counts, "exclusion": exclusion},
    ).fetchone()
    if form.measured_from_wall_mm > limit_mm(span):
        status = conn.execute(
            """
            UPDATE span_trials SET status='retest_required', rejection='Field reading entered the protected strip'
            WHERE id=%s RETURNING status
            """,
            (trial_id,),
        ).fetchone()["status"]
    else:
        status = selected["status"]
    return {"reading": reading, "trial_status": status}


def _eligible_tickets(measurements, reviewer):
    """Tickets that carry signoff weight and were measured by somebody else."""
    return [
        m for m in measurements
        if m["counts_for_signoff"] and m["observed_by"] != reviewer
    ]


def sign(conn, trial_id, reviewer):
    _span, selected = _open_trial(conn, trial_id)
    if selected["within_calibration_range"] is False:
        raise DomainError(409, "An out-of-range trial cannot be signed; re-sample within the calibration envelope")
    measurements = readings(conn, trial_id)
    independent = _eligible_tickets(measurements, reviewer)
    if len(independent) < 2:
        excluded = [m["field_ticket"] for m in measurements if not m["counts_for_signoff"]]
        detail = "The reviewer needs two separate in-range field tickets observed by somebody else"
        if excluded:
            detail += f"; archived without weight: {', '.join(excluded)}"
        raise DomainError(409, detail)
    return conn.execute(
        """
        UPDATE span_trials SET status='signed', signed_by=%s, signed_at=now()
        WHERE id=%s RETURNING *
        """,
        (reviewer, trial_id),
    ).fetchone()
