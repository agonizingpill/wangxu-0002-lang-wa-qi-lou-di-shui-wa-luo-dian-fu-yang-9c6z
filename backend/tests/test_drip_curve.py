"""Range envelope math used by both trial proposals and street tickets."""
from datetime import date

import pytest

from core.errors import DomainError
from domain import drip_curve
from domain.drip_curve import fit_curve, out_of_range_fields, predict_mm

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
}

POINT = {"slope_deg": 26, "rain_mm_h": 90, "crosswind_m_s": 2}


def test_points_on_the_envelope_boundary_count_as_in_range():
    assert out_of_range_fields(MODEL, POINT) == []
    assert predict_mm(MODEL, POINT) >= 0


def test_combined_point_outside_on_any_axis_is_flagged_with_every_axis():
    outside = out_of_range_fields(
        MODEL, {"slope_deg": 30, "rain_mm_h": 120, "crosswind_m_s": 5}
    )
    assert outside == ["slope_deg", "rain_mm_h", "crosswind_m_s"]


def test_field_ticket_only_brings_rain_and_wind_axes():
    # FieldReading has no slope axis; it must still be judged on the axes it carries.
    assert out_of_range_fields(MODEL, {"rain_mm_h": 95, "crosswind_m_s": 2}) == ["rain_mm_h"]
    assert out_of_range_fields(MODEL, {"rain_mm_h": 80, "crosswind_m_s": -2}) == []


def test_predict_refuses_extrapolation_with_the_first_offending_axis():
    with pytest.raises(DomainError) as exc:
        predict_mm(MODEL, {**POINT, "crosswind_m_s": -3})
    assert "crosswind_m_s" in exc.value.detail


def _rig_row(day, session, slope, rain, wind, landing):
    return {
        "measured_on": date(2026, 2, day),
        "rig_session": session,
        "slope_deg": slope,
        "rain_mm_h": rain,
        "crosswind_m_s": wind,
        "landing_mm": landing,
    }


def test_fit_curve_rejects_when_holdout_day_leaves_the_training_envelope():
    # Earlier rig days only covered rain up to 90 mm/h; the held-out last day
    # pushes rain to 150 mm/h, which never appeared in training.
    rows = []
    for day in (1, 2, 3):
        for idx, (slope, rain, wind) in enumerate(
            [(10, 30, -2), (10, 90, 2), (26, 30, 2), (26, 90, -2), (16, 52, 0)]
        ):
            rows.append(_rig_row(day, f"S{day}{idx}", slope, rain, wind, 400.0 + idx))
    for idx, (slope, rain, wind) in enumerate(
        [(10, 150, -2), (10, 150, 2), (26, 150, 2), (26, 150, -2), (16, 150, 0)]
    ):
        rows.append(_rig_row(4, f"S4{idx}", slope, rain, wind, 500.0 + idx))
    with pytest.raises(DomainError) as exc:
        fit_curve(rows)
    assert "training limits" in exc.value.detail


def test_fit_curve_records_limits_from_training_rows_only():
    rows = []
    for day in (1, 2, 3, 4, 5):
        for idx, (slope, rain, wind) in enumerate(
            [(10, 30, -2), (10, 90, 2), (26, 30, 2), (26, 90, -2), (16, 52, 0)]
        ):
            rows.append(_rig_row(day, f"S{day}{idx}", slope, rain, wind, 400.0 + idx + day))
    result = fit_curve(rows)
    assert result["training_limits"]["slope_deg"] == [10, 26]
    assert result["training_limits"]["rain_mm_h"] == [30, 90]
    assert result["training_limits"]["crosswind_m_s"] == [-2, 2]
    assert result["training_rows"] == 20
    assert result["holdout_rows"] == 5
