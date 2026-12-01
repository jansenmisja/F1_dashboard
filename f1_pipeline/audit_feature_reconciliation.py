
"""Audit-only feature registry reconciliation.

Historical registry contracts are preserved.

Reconstructed feature formulas are tested against
stored historical reference values.

Unconfirmed legacy classifications remain undefined.

No automatic promotion, retraining or registry mutation.
"""

import hashlib
import json
import math

import numpy as np
import pandas as pd


POLICY_VERSION = "feature_registry_reconstruction_v1"


POST_RACE_ONLY_FEATURES = {
    "ActualPoleToFastestLapGap_sec",
    "PoleGapError_sec",
    "OpportunityUnderestimatedFlag",
}


NUMERIC_FEATURES = (
    "PoleRecordRatio",
    "PoleRecordGapPerKm",
    "PoleRecord_x_RaceTemp",
    "PoleRecord_x_Humidity",
    "TurnDensity_x_AvgSpeed",
    "BrakeIntensity_x_TurnDensity",
    "PredictedPoleToFastestLapGap_sec",
    "ActualPoleToFastestLapGap_sec",
    "PoleGapError_sec",
)


def number(row, field):

    try:
        value = float(row[field])

    except (KeyError, TypeError, ValueError):
        return None

    if not math.isfinite(value):
        return None

    return value


def safe_ratio(a, b):

    if a is None or b is None or b <= 0:
        return None

    return a / b


def safe_product(a, b):

    if a is None or b is None:
        return None

    return a * b


def difference(a, b):

    if a is None or b is None:
        return None

    return a - b


def feature_values(row, source_map):

    pole = number(row, "PoleTime_sec")
    record = number(row, "RecordLap_sec")

    predicted = number(
        row, "PredictedFastestLap_sec"
    )

    actual = number(
        row, "ActualFastestLap_sec"
    )

    temp = number(row, "R_airtemp_mean")
    humidity = number(row, "R_humidity_mean")

    # Source column names are supplied explicitly,
    # based on the actual repository schema.

    length = number(
        row, source_map["length"]
    )

    density = number(
        row, source_map["turn_density"]
    )

    speed = number(
        row, source_map["average_speed"]
    )

    brake = number(
        row, source_map["brake_intensity"]
    )

    gap = difference(pole, record)

    predicted_gap = difference(
        predicted, pole
    )

    actual_gap = difference(
        actual, pole
    )

    error = difference(
        predicted_gap, actual_gap
    )

    result = {
        "PoleRecordRatio":
            safe_ratio(gap, record),

        "PoleRecordGapPerKm":
            safe_ratio(gap, length),

        "PoleRecord_x_RaceTemp":
            safe_product(gap, temp),

        "PoleRecord_x_Humidity":
            safe_product(gap, humidity),

        "TurnDensity_x_AvgSpeed":
            safe_product(density, speed),

        "BrakeIntensity_x_TurnDensity":
            safe_product(brake, density),

        "PredictedPoleToFastestLapGap_sec":
            predicted_gap,

        "ActualPoleToFastestLapGap_sec":
            actual_gap,

        "PoleGapError_sec":
            error,

        # Do not invent historical materiality thresholds.

        "OpportunityUnderestimatedFlag": None,
    }

    return result


def compare_historical_features(
    overview,
    legacy_values,
    source_map
):

    if overview.duplicated(
        ["Year", "gp_slug"]
    ).any():

        raise ValueError(
            "Duplicate overview event identity"
        )

    if legacy_values.duplicated(
        ["Year", "gp_slug"]
    ).any():

        raise ValueError(
            "Duplicate legacy feature event identity"
        )

    lookup = overview.set_index(
        ["Year", "gp_slug"]
    )

    results = []

    for _, reference in legacy_values.iterrows():

        identity = (
            int(reference["Year"]),
            str(reference["gp_slug"])
        )

        if identity not in lookup.index:

            raise ValueError(
                f"Reference event unavailable: {identity}"
            )

        current = lookup.loc[identity]

        calculated = feature_values(
            current, source_map
        )

        for feature in NUMERIC_FEATURES:

            expected = number(
                reference, feature
            )

            observed = calculated.get(feature)

            if expected is None:

                # Missing historical evidence is not
                # silently converted into a numeric reference.

                status = "NO_REFERENCE"

                delta = None

            elif observed is None:

                status = "MISSING_INPUT"

                delta = None

            else:

                delta = observed - expected

                status = (
                    "PASS"
                    if abs(delta) <= 0.0011
                    else "MISMATCH"
                )

            results.append({
                "Year": identity[0],
                "gp_slug": identity[1],
                "FeatureName": feature,
                "ReferenceValue": expected,
                "CalculatedValue": observed,
                "Difference": delta,
                "Status": status,
            })

    return pd.DataFrame(results)


def evidence_reconciliation(
    overview,
    registry,
    registry_state,
    forward_register,
    source_map,
    validated_features,
    target_year,
    target_slug,
):

    if registry["FeatureName"].duplicated().any():

        raise ValueError(
            "Duplicate feature registry identity"
        )

    if registry_state["FeatureName"].duplicated().any():

        raise ValueError(
            "Duplicate registry state identity"
        )

    if set(registry["FeatureName"]) != set(
        registry_state["FeatureName"]
    ):

        raise ValueError(
            "Registry and state feature sets differ"
        )

    target = overview.loc[
        overview["Year"].eq(int(target_year))
        & overview["gp_slug"].eq(str(target_slug))
    ]

    if len(target) != 1:

        raise ValueError(
            "Target race identity must be unique"
        )

    target = target.iloc[0]

    prefix = overview.loc[
        overview["Year"].lt(int(target_year))
        |
        (
            overview["Year"].eq(int(target_year))
            & overview["Race #"].le(
                target["Race #"]
            )
        )
    ].copy()

    if prefix.duplicated(
        ["Year", "gp_slug"]
    ).any():

        raise ValueError(
            "Duplicate evidence event identity"
        )

    # Existing forward register is only inspected.
    # No new promotion-grade status is inferred.

    if forward_register[
        "race_event_id"
    ].duplicated().any():

        raise ValueError(
            "Duplicate forward-register identity"
        )

    forward = forward_register.copy()

    eligible = forward["GovernanceEligible"].map(
        lambda value:
            str(value).strip().lower()
            in {"true", "1", "1.0"}
    )

    eligible &= forward["EvidenceClass"].eq(
        "PROMOTION_GRADE_EVALUATED"
    )

    existing_grade_ids = set(
        forward.loc[
            eligible, "race_event_id"
        ].astype(str)
    )

    population = []

    for _, row in prefix.iterrows():

        values = feature_values(
            row, source_map
        )

        population.append({
            "race_event_id":
                f"{int(row['Year'])}_{row['gp_slug']}",

            "Year": int(row["Year"]),

            "gp_slug": str(row["gp_slug"]),

            "RaceStatus": row["RaceStatus"],

            **values,
        })

    population = pd.DataFrame(population)

    # Count valid values independently for each feature.

    results = []

    for _, entry in registry.iterrows():

        feature = str(entry["FeatureName"])

        validated = feature in validated_features

        if (
            feature not in population.columns
            or not validated
        ):

            historical_n = None
            evaluated_n = None
            grade_n = None

            status = "FORMULA_UNCONFIRMED"

        else:

            numeric = pd.to_numeric(
                population[feature],
                errors="coerce"
            )

            valid = np.isfinite(numeric)

            historical_n = int(valid.sum())

            evaluated_n = int(
                (
                    valid
                    & population[
                        "RaceStatus"
                    ].eq("evaluated")
                ).sum()
            )

            grade_n = int(
                (
                    valid
                    & population[
                        "RaceStatus"
                    ].eq("evaluated")
                    & population[
                        "race_event_id"
                    ].isin(existing_grade_ids)
                ).sum()
            )

            status = "COUNT_PREVIEW_ONLY"

        original_state = registry_state.loc[
            registry_state[
                "FeatureName"
            ].eq(feature)
        ].iloc[0]

        monitor_only = (
            feature in POST_RACE_ONLY_FEATURES
            or str(
                entry["FeatureClass"]
            ).lower() == "monitor_only"
        )

        results.append({
            "FeatureName": feature,
            "FeatureClass": entry["FeatureClass"],

            "PostRaceOrMonitorOnly":
                bool(monitor_only),

            "FormulaHistoricallyValidated":
                bool(validated),

            "StoredHistoricalN":
                original_state[
                    "n_historical_cases"
                ],

            "StoredEvaluatedN":
                original_state[
                    "n_evaluated_cases"
                ],

            "StoredPromotionGradeN":
                original_state[
                    "n_promotion_grade_forward_cases"
                ],

            "PreviewHistoricalN":
                historical_n,

            "PreviewEvaluatedN":
                evaluated_n,

            "PreviewExistingGradeRegisterLinkedN":
                grade_n,

            "StoredForwardEvidenceStatus":
                original_state[
                    "ForwardEvidenceStatus"
                ],

            "ReconciliationStatus": status,

            "PromotionEligible": 0,

            "AutoPromotionAllowed": 0,

            "OperationalFeatureChangeAllowed": 0,

            "AuditOnly": 1,
        })

    return population, pd.DataFrame(results)


def transition_alert(
    feature_name,
    old_status,
    new_status,
    event_id,
    run_id,
    *,
    approved_transition=False,
    existing_alert_ids=None,
):

    existing_alert_ids = set(
        existing_alert_ids or []
    )

    # F08 — proposed alerting rule.
    # No bootstrap alerts.
    # No alerts for unchanged states.
    # No alerts from unapproved evidence transitions.

    if (
        old_status is None
        or not str(old_status).strip()
        or pd.isna(old_status)
        or old_status == new_status
        or not approved_transition
    ):

        return None

    payload = {
        "PolicyVersion": POLICY_VERSION,
        "FeatureName": str(feature_name),
        "PreviousStatus": str(old_status),
        "NewStatus": str(new_status),
        "race_event_id": str(event_id),
        "RunID": str(run_id),
    }

    alert_id = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":")
        ).encode()
    ).hexdigest()

    if alert_id in existing_alert_ids:
        return None

    return {
        **payload,
        "AlertID": alert_id,
        "ManualReviewRequired": True,
        "AutoPromotionAllowed": False,
        "AutoRetrainingAllowed": False,
        "AuditOnly": True,
    }
