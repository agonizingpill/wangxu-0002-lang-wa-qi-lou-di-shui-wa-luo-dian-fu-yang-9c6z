"""Translate the drip curve from tile lip to protected pedestrian line."""
from core.errors import DomainError
from domain import arcade_book
from domain.calibrations import calibration
from domain.drip_curve import out_of_range_fields, predict_mm


def limit_mm(span):
    return span["pedestrian_line_mm"] - span["clearance_mm"]


def range_rejection(model, form):
    """Explain a combined slope / rain / wind point outside the fit envelope."""
    outside = out_of_range_fields(model, form.model_dump())
    if not outside:
        return None
    limits = model["training_limits"]
    spans = ", ".join(f"{field} {limits[field][0]}..{limits[field][1]}" for field in outside)
    return (
        "Combined slope, rainfall and crosswind leave the calibration envelope "
        f"({spans}); the revision is archived for re-sampling"
    )


def evaluate(conn, span_id, form):
    span = arcade_book.span(conn, span_id, lock=True)
    previous = arcade_book.latest_trial(conn, span_id)
    if previous and previous["status"] == "signed":
        raise DomainError(409, "A signed arcade span has closed its fitting ledger")
    if previous and previous["status"] == "awaiting_field":
        raise DomainError(409, "Record the current field trial before proposing another angle")
    selected = calibration(conn, form.calibration_id)
    model = selected["model"]
    if selected["job_status"] != "succeeded" or model is None:
        raise DomainError(409, "Choose a completed tile calibration")
    revision = previous["revision"] + 1 if previous else 1
    rejection = range_rejection(model, form)
    if rejection:
        return arcade_book.insert_out_of_range_trial(conn, span_id, revision, form, rejection)
    predicted = span["lip_projection_mm"] + predict_mm(model, form.model_dump())
    upper = round(predicted + model["holdout_p90_absolute_error_mm"], 2)
    rejection = "Estimated drip line enters the protected strip" if upper > limit_mm(span) else None
    return arcade_book.insert_trial(
        conn, span_id, revision, form,
        round(predicted, 2), upper, rejection,
    )
