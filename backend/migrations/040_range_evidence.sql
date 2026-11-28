-- Range decisions are evidence: keep the numbers even when a point is rejected.
-- A span trial whose combined slope / rainfall / crosswind point sits outside
-- the calibration's training envelope is archived as a retest instead of being
-- refused outright.
ALTER TABLE span_trials
    ADD COLUMN within_calibration_range boolean,
    ADD COLUMN range_rejection text;

-- Field tickets are always archived, but a ticket outside the calibration
-- envelope never counts as signoff evidence.
ALTER TABLE field_readings
    ADD COLUMN counts_for_signoff boolean NOT NULL DEFAULT true,
    ADD COLUMN exclusion_reason text;
