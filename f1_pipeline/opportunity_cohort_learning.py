
"""Reconstructed opportunity and cohort analytics.

Historic cohort memberships are treated as reference data.
New Qatar cohorts are descriptive research populations.

No inferred legacy classification thresholds.
No automatic promotion, retraining or prediction correction.
"""

import math
import pandas as pd
import numpy as np


POLICY_VERSION = "opportunity_cohort_research_v1"


SUMMARY_NUMERIC_COLUMNS = (
    "n_cases",
    "MeanPredictedPoleGap_sec",
    "MedianPredictedPoleGap_sec",
    "MeanActualPoleGap_sec",
    "MedianActualPoleGap_sec",
    "MeanPoleGapError_sec",
    "MedianPoleGapError_sec",
    "MeanPoleGapAbsError_sec",
    "P75_ActualPoleGap_sec",
    "P90_ActualPoleGap_sec",
    "P75_PoleGapError_sec",
    "P90_PoleGapError_sec",
    "OpportunityUnderestimatedRate",
)


def opportunity_learning(numeric_audit, weather_audit):

    if numeric_audit["race_event_id"] != (
        weather_audit["race_event_id"]
    ):
        raise ValueError("Audit event mismatch")

    if weather_audit.get("AuditOnly") != 1:
        raise ValueError("Audit-only weather evidence required")

    opportunity = dict(
        numeric_audit["Opportunity"]
    )

    gap_error = float(
        opportunity["OpportunityGapError_sec"]
    )

    opportunity.update({
        "PolicyVersion": POLICY_VERSION,

        "race_event_id":
            numeric_audit["race_event_id"],

        "RunID": weather_audit["RunID"],

        "PredictionRowHash":
            weather_audit["PredictionRowHash"],

        "ObservedDirection": (
            "opportunity_underestimated"
            if gap_error > 0
            else "opportunity_overestimated"
            if gap_error < 0
            else "no_gap_error"
        ),

        # Descriptive comparisons only.
        # Not reconstructed legacy materiality flags.

        "ActualCloserToPole_DescriptiveFlag":
            int(gap_error > 0),

        "ActualCloserToRecord_DescriptiveFlag":
            int(
                opportunity["ActualRecordOffset_sec"]
                < opportunity["PredictedRecordOffset_sec"]
            ),

        "RaceConditionRealized":
            weather_audit["RaceConditionRealized"],

        "FastestLapCondition":
            weather_audit["FastestLapCondition"],

        "RainPaceRelevantFlag":
            weather_audit["RainPaceRelevantFlag"],

        "HotDryRaceFlag": None,

        "OpportunityLearningLabel":
            "UNCONFIRMED",

        "LegacyClassificationStatus":
            "RULES_UNCONFIRMED",

        "OperationalPredictionAdjusted": 0,

        "OperationalUseAllowed": 0,

        "AuditOnly": 1,
    })

    return opportunity


def summarize_cohort(frame, include_legacy_flag=False):

    if frame.empty:
        raise ValueError("Empty cohort")

    if frame.duplicated(
        ["Year", "gp_slug"]
    ).any():
        raise ValueError("Duplicate event in cohort")

    cols = [
        "PredictedPoleGap_sec",
        "ActualPoleGap_sec",
        "PoleGapError_sec",
        "PoleGapAbsError_sec"
    ]

    d = frame.copy()

    for col in cols:

        d[col] = pd.to_numeric(
            d[col], errors="coerce"
        )

    if not np.isfinite(
        d[cols].to_numpy(float)
    ).all():
        raise ValueError("Invalid cohort metric")

    p = d["PredictedPoleGap_sec"]
    a = d["ActualPoleGap_sec"]
    e = d["PoleGapError_sec"]
    ae = d["PoleGapAbsError_sec"]

    # Historical rows were rounded to three decimals.
    # Allow for their existing serialization precision.

    if not np.allclose(
        p - a, e,
        atol=0.0011, rtol=0
    ):
        raise ValueError("Pole gap error inconsistency")

    if not np.allclose(
        e.abs(), ae,
        atol=0.0011, rtol=0
    ):
        raise ValueError("Absolute gap error inconsistency")

    result = {
        "n_cases": int(len(d)),

        "MeanPredictedPoleGap_sec":
            float(p.mean()),

        "MedianPredictedPoleGap_sec":
            float(p.median()),

        "MeanActualPoleGap_sec":
            float(a.mean()),

        "MedianActualPoleGap_sec":
            float(a.median()),

        "MeanPoleGapError_sec":
            float(e.mean()),

        "MedianPoleGapError_sec":
            float(e.median()),

        "MeanPoleGapAbsError_sec":
            float(ae.mean()),

        "P75_ActualPoleGap_sec":
            float(a.quantile(
                0.75, interpolation="linear"
            )),

        "P90_ActualPoleGap_sec":
            float(a.quantile(
                0.90, interpolation="linear"
            )),

        "P75_PoleGapError_sec":
            float(e.quantile(
                0.75, interpolation="linear"
            )),

        "P90_PoleGapError_sec":
            float(e.quantile(
                0.90, interpolation="linear"
            )),
    }

    if include_legacy_flag:

        flags = pd.to_numeric(
            d["OpportunityUnderestimatedFlag"],
            errors="coerce"
        )

        if not flags.isin([0, 1]).all():
            raise ValueError(
                "Invalid historical opportunity flag"
            )

        result["OpportunityUnderestimatedRate"] = (
            float(flags.mean())
        )

    else:

        # No legacy threshold is invented.

        result["OpportunityUnderestimatedRate"] = None

        result["PositiveGapErrorRate_Descriptive"] = (
            float(e.gt(0).mean())
        )

    return result


def historical_cohort_regression(detail, summary):

    results = []

    for _, reference in summary.iterrows():

        name = reference["Cohort"]

        selected = detail.loc[
            detail["Cohort"].eq(name)
        ]

        calculated = summarize_cohort(
            selected,
            include_legacy_flag=True
        )

        for col in SUMMARY_NUMERIC_COLUMNS:

            expected = float(reference[col])
            observed = float(calculated[col])

            tolerance = (
                0.0 if col == "n_cases"
                else 0.0011
            )

            passed = (
                abs(observed - expected) <= tolerance
            )

            results.append({
                "Cohort": str(name),
                "Metric": col,
                "Expected": expected,
                "Calculated": round(observed, 6),
                "Difference": round(
                    observed - expected, 6
                ),
                "Tolerance": tolerance,
                "Passed": bool(passed),
            })

    return pd.DataFrame(results)


def build_research_cohorts(
    overview,
    target_year,
    target_slug,
):

    d = overview.copy()

    required = [
        "Year",
        "Race #",
        "gp_slug",
        "RaceStatus",
        "Track_type",
        "Downforce_profile",
        "IsSprintWeekend",
        "R_airtemp_mean",
        "R_rain_sum",
        "PoleTime_sec",
        "RecordLap_sec",
        "PredictedFastestLap_sec",
        "ActualFastestLap_sec",
    ]

    missing = [
        c for c in required
        if c not in d.columns
    ]

    if missing:
        raise ValueError(
            "Missing cohort inputs: " + str(missing)
        )

    numeric_cols = [
        "Year",
        "Race #",
        "IsSprintWeekend",
        "R_airtemp_mean",
        "R_rain_sum",
        "PoleTime_sec",
        "RecordLap_sec",
        "PredictedFastestLap_sec",
        "ActualFastestLap_sec",
    ]

    for col in numeric_cols:

        d[col] = pd.to_numeric(
            d[col], errors="coerce"
        )

    if (
        d.duplicated(["Year", "gp_slug"]).any()
        or d.duplicated(["Year", "Race #"]).any()
    ):
        raise ValueError("Duplicate event identity")

    target = d.loc[
        d["Year"].eq(int(target_year))
        & d["gp_slug"].eq(str(target_slug))
    ]

    if len(target) != 1:
        raise ValueError("Target event not unique")

    t = target.iloc[0]

    # Exclude all events after target.
    # Use evaluated events only for new learning cohorts.
    # This is NOT the historical cumulative KPI population.

    prefix = d.loc[
        d["Year"].lt(t["Year"])
        |
        (
            d["Year"].eq(t["Year"])
            & d["Race #"].le(t["Race #"])
        )
    ].copy()

    lap_cols = [
        "PoleTime_sec",
        "RecordLap_sec",
        "PredictedFastestLap_sec",
        "ActualFastestLap_sec"
    ]

    lap_values = prefix[lap_cols].to_numpy(float)

    valid = (
        np.isfinite(lap_values).all(axis=1)
        & (lap_values > 0).all(axis=1)
        & prefix["RaceStatus"].eq("evaluated")
    )

    population = prefix.loc[valid].copy()

    population["PredictedPoleGap_sec"] = (
        population["PredictedFastestLap_sec"]
        - population["PoleTime_sec"]
    )

    population["ActualPoleGap_sec"] = (
        population["ActualFastestLap_sec"]
        - population["PoleTime_sec"]
    )

    population["PoleGapError_sec"] = (
        population["PredictedPoleGap_sec"]
        - population["ActualPoleGap_sec"]
    )

    population["PoleGapAbsError_sec"] = (
        population["PoleGapError_sec"].abs()
    )

    population["PoleMinusRecord_sec"] = (
        population["PoleTime_sec"]
        - population["RecordLap_sec"]
    )

    # New descriptive cohorts:
    # exact zero forecast rain, NOT verified dry track.
    # No unproven near-dry or hot/dry threshold.

    dry_forecast = population["R_rain_sum"].eq(0)

    same_year = population["Year"].eq(
        int(target_year)
    )

    same_track = (
        population["Track_type"].notna()
        & population["Track_type"].eq(t["Track_type"])
    )

    same_downforce = (
        population["Downforce_profile"].notna()
        & population["Downforce_profile"].eq(
            t["Downforce_profile"]
        )
    )

    same_sprint = (
        population["IsSprintWeekend"].notna()
        & population["IsSprintWeekend"].eq(
            t["IsSprintWeekend"]
        )
    )

    definitions = {
        "research_all_evaluated":
            pd.Series(True, index=population.index),

        "research_same_year":
            same_year,

        "research_zero_rain_forecast":
            dry_forecast,

        "research_same_year_zero_rain_forecast":
            same_year & dry_forecast,

        "research_zero_rain_same_track":
            dry_forecast & same_track,

        "research_zero_rain_same_downforce":
            dry_forecast & same_downforce,

        "research_zero_rain_same_sprint":
            dry_forecast & same_sprint,

        "research_zero_rain_same_downforce_sprint":
            dry_forecast & same_downforce & same_sprint,
    }

    details = []
    summaries = []

    for name, mask in definitions.items():

        selected = population.loc[mask].copy()

        if selected.empty:

            summaries.append({
                "Cohort": name,
                "n_cases": 0,
                "SampleStrength": "no_data",
                "Recommendation": "no_change",
                "OperationalUseAllowed": 0,
                "AuditOnly": 1,
            })

            continue

        selected["Cohort"] = name

        details.append(
            selected[
                [
                    "Cohort",
                    "Year",
                    "gp_slug",
                    "Track_type",
                    "Downforce_profile",
                    "IsSprintWeekend",
                    "R_airtemp_mean",
                    "R_rain_sum",
                    "PoleMinusRecord_sec",
                    "PredictedPoleGap_sec",
                    "ActualPoleGap_sec",
                    "PoleGapError_sec",
                    "PoleGapAbsError_sec",
                ]
            ]
        )

        metrics = summarize_cohort(
            selected,
            include_legacy_flag=False
        )

        summaries.append({
            "Cohort": name,
            **metrics,

            # Only the historical n<=2 insufficiency
            # is supported by available references.

            "SampleStrength": (
                "insufficient"
                if len(selected) <= 2
                else "descriptive_only"
            ),

            "CandidatePoleGapRiskThreshold_sec": None,

            "Recommendation": (
                "no_change_insufficient_sample"
                if len(selected) <= 2
                else "no_change_rules_unconfirmed"
            ),

            "LegacyCohortEquivalenceConfirmed": False,

            "OperationalUseAllowed": 0,
            "AuditOnly": 1,
        })

    detail = (
        pd.concat(details, ignore_index=True)
        if details
        else pd.DataFrame()
    )

    return detail, pd.DataFrame(summaries)
