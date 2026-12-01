
"""Post-race audit core.

Reconstructed from historical audit contracts.

Only deterministic numeric business logic is enabled.
Unverified classifications must remain blocked.

No model training.
No model promotion.
No historical feature mutation.
"""

from datetime import datetime, timezone
import math
import hashlib
import json

import pandas as pd

from .evaluation import (
    calculate_evaluation_metrics,
)

AUDIT_POLICY_VERSION = (
    "post_race_reconstruction_v1"
)

OPERATIONAL_MODEL = "GBR"

REQUIRED_AUDITS = (
    "realized_forward_evaluation",
    "actual_rain_verification",
    "opportunity_window_learning",
    "cohort_audit",
    "audit_feature_registry",
    "forward_evidence_alerting",
    "recordlap_control",
)

def positive(value, name):

    value = float(value)

    if not math.isfinite(value) or value <= 0:

        raise ValueError(
            f"{name} must be finite and positive"
        )

    return value


def event_row(frame, year, slug):

    mask = (
        pd.to_numeric(
            frame["Year"],
            errors="coerce"
        ).eq(int(year))
        & frame["gp_slug"]
        .astype(str)
        .eq(str(slug))
    )

    if int(mask.sum()) != 1:

        raise ValueError(
            "Exactly one matching event required"
        )

    return frame.loc[mask].iloc[0]


def round3(value):

    value = float(value)

    if math.isnan(value):
        return None

    if not math.isfinite(value):
        raise ValueError("Non-finite audit metric")

    return round(value, 3)


def numeric_race_audit(row):

    year = int(row["Year"])
    slug = str(row["gp_slug"])

    if row["RaceStatus"] != "evaluated":

        raise ValueError(
            "Numeric audit requires evaluated race"
        )

    p_gbr = positive(
        row["Pred_GBR"], "Pred_GBR"
    )

    p_xgb = positive(
        row["Pred_XGB"], "Pred_XGB"
    )

    p_cat = positive(
        row["Pred_CAT"], "Pred_CAT"
    )

    prediction = positive(
        row["PredictedFastestLap_sec"],
        "OperationalPrediction"
    )

    actual = positive(
        row["ActualFastestLap_sec"],
        "ActualFastestLap_sec"
    )

    pole = positive(
        row["PoleTime_sec"], "PoleTime_sec"
    )

    record = positive(
        row["RecordLap_sec"], "RecordLap_sec"
    )

    metrics = calculate_evaluation_metrics(
        pred_gbr=p_gbr,
        pred_xgb=p_xgb,
        pred_cat=p_cat,
        predicted_fastest_lap_sec=prediction,
        actual_fastest_lap_sec=actual,
        record_lap_sec=record,
    )

    predictions = {
        "GBR": p_gbr,
        "XGB": p_xgb,
        "CAT": p_cat
    }

    model_errors = {
        model: abs(value - actual)
        for model, value in predictions.items()
    }

    minimum_error = min(model_errors.values())

    # Do not silently select a model in case of a tie.

    best_models = [
        model
        for model, error in model_errors.items()
        if math.isclose(
            error,
            minimum_error,
            abs_tol=1e-9,
            rel_tol=0
        )
    ]

    model_evidence = []

    for model, value in predictions.items():

        error = value - actual

        rank = 1 + sum(
            other < abs(error) - 1e-9
            for other in model_errors.values()
        )

        model_evidence.append({
            "Model": model,
            "Prediction_sec": round3(value),
            "ActualFastestLap_sec": round3(actual),
            "Error_sec": round3(error),
            "AbsError_sec": round3(abs(error)),
            "APE_pct": round3(
                abs(error) / actual * 100
            ),
            "OperationalModelFlag":
                int(model == OPERATIONAL_MODEL),
            "RaceModelRank": rank,
            "AutoPromotionAllowed": 0,
            "AuditOnly": 1,
        })

    predicted_pole_gap = prediction - pole
    actual_pole_gap = actual - pole

    gap_error = (
        predicted_pole_gap - actual_pole_gap
    )

    pole_gap = {
        "PoleTime_sec": round3(pole),

        "PredictedPoleToFastestLapGap_sec":
            round3(predicted_pole_gap),

        "ActualPoleToFastestLapGap_sec":
            round3(actual_pole_gap),

        "PoleGapError_sec":
            round3(gap_error),

        "PoleGapAbsError_sec":
            round3(abs(gap_error)),

        # Descriptive direction, not a recovered
        # historical classification threshold.

        "ObservedDirection": (
            "predicted_gap_larger"
            if gap_error > 1e-9
            else "predicted_gap_smaller"
            if gap_error < -1e-9
            else "equal_gap"
        ),

        "HistoricalLearningLabel":
            "UNCONFIRMED",

        "AuditOnly": 1,
    }

    opportunity = {
        "PredictedPoleGap_sec":
            round3(predicted_pole_gap),

        "ActualPoleGap_sec":
            round3(actual_pole_gap),

        "PredictedRecordOffset_sec":
            round3(prediction - record),

        "ActualRecordOffset_sec":
            round3(actual - record),

        "OpportunityGapError_sec":
            round3(gap_error),

        "OpportunityLearningLabel":
            "UNCONFIRMED",

        "OperationalPredictionAdjusted": 0,
        "AuditOnly": 1,
    }

    return {
        "PolicyVersion": AUDIT_POLICY_VERSION,

        "race_event_id": f"{year}_{slug}",

        "Year": year,
        "gp_slug": slug,

        "OperationalModel": OPERATIONAL_MODEL,

        "RaceMetrics": {
            name: round3(value)
            for name, value in vars(metrics).items()
        },

        "BestModels": best_models,

        "BestModelAbsError_sec":
            round3(minimum_error),

        "ModelEvidence": model_evidence,

        "PoleGap": pole_gap,

        "Opportunity": opportunity,

        "PromotionGradeConfirmed": False,

        "AutoPromotionAllowed": 0,

        "AutoRetrainingAllowed": 0,
    }


def validate_prediction_link(
    overview_row,
    ledger,
    model_log,
):

    from .prediction import _timing_record_hash

    year = int(overview_row["Year"])
    slug = str(overview_row["gp_slug"])

    event_id = f"{year}_{slug}"

    matches = ledger.loc[
        ledger["race_event_id"]
        .astype(str)
        .eq(event_id)
    ]

    if len(matches) != 1:

        raise ValueError(
            "Immutable prediction must be unique"
        )

    prediction = matches.iloc[0]

    if str(prediction["ImmutableFlag"]) not in (
        "1", "1.0", "True"
    ):

        raise ValueError(
            "Prediction must be immutable"
        )

    if prediction["PredictionHashMethod"] != (
        "csv_payload_manifest_v1"
    ):

        raise ValueError(
            "Unsupported prediction hash method"
        )

    prediction_hash = str(
        prediction["PredictionRowHash"]
    )

    if prediction_hash != _timing_record_hash(
        prediction
    ):

        raise ValueError(
            "Immutable prediction hash invalid"
        )

    protected_fields = (
        "Pred_GBR",
        "Pred_XGB",
        "Pred_CAT",
        "PredictedFastestLap_sec",
        "RecordLap_sec",
    )

    for field in protected_fields:

        if positive(
            overview_row[field], field
        ) != positive(
            prediction[field], field
        ):

            raise ValueError(
                f"Prediction mismatch: {field}"
            )

    if str(
        overview_row["CircuitLayoutSlug"]
    ) != str(
        prediction["CircuitLayoutSlug"]
    ):

        raise ValueError(
            "Circuit layout mismatch"
        )

    run_id = str(prediction["RunID"])

    linked_log = model_log.loc[
        model_log["RunID"]
        .astype(str)
        .eq(run_id)

        & model_log["PredictionRowHash"]
        .astype(str)
        .eq(prediction_hash)

        & pd.to_numeric(
            model_log["Year"],
            errors="coerce"
        ).eq(year)

        & model_log["gp_slug"]
        .astype(str)
        .eq(slug)
    ]

    if len(linked_log) != 1:

        raise ValueError(
            "Unique model-log linkage required"
        )

    if int(prediction["TrainingMaxYear"]) > 2024:

        raise ValueError(
            "Training-year guard violated"
        )

    if int(prediction["TrainingMinYear"]) < 2017:

        raise ValueError(
            "Training-year guard violated"
        )

    if prediction["PostPredictPlausibilityStatus"] != (
        "passed"
    ):

        raise ValueError(
            "Post-prediction plausibility not passed"
        )

    return {
        "race_event_id": event_id,
        "RunID": run_id,

        "PredictionRowHash": prediction_hash,

        "PredictionTimestampUTC": str(
            prediction["PredictionTimestampUTC"]
        ),

        "ImmutablePredictionVerified": True,

        "ModelLogLinked": True,

        "CATFallbackUsed": int(
            prediction["CATFallbackUsed"]
        ),

        "TrainingMaxYear": int(
            prediction["TrainingMaxYear"]
        ),

        "FeatureCount": int(
            prediction["FeatureCount"]
        ),

        "PromotionGradeConfirmed": False,
    }


def completion_gate(audit_status):

    blockers = [
        name for name in REQUIRED_AUDITS
        if audit_status.get(name) != "PASS"
    ]

    return {
        "WorkflowComplete": not blockers,
        "Blockers": blockers,
        "AutoPromotionAllowed": False,
        "AutoRetrainingAllowed": False,
    }
