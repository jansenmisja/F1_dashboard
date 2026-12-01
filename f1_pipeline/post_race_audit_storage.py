
"""Versioned post-race audit storage.

Append-only evidence records, linked to immutable predictions.
No retrospective promotion-grade certification.
No operational model or feature changes.

The Qatar workflow is a reviewed evidence reconstruction.
This is not yet a generic production-ready post-race service.
"""

from datetime import datetime, timezone
from pathlib import Path

import hashlib
import json
import math

import numpy as np
import pandas as pd

from .config import CONFIG
from .io import read_csv_checked, safe_commit_many
from .storage_transactions import transactional

from .post_race_audits import (
    event_row,
    numeric_race_audit,
    validate_prediction_link,
    completion_gate,
)

from .evaluation import (
    get_actual_start_timing_summary,
)

from .weather_reliability import build_weather_audit

from .weather_track_classification import (
    finalize_qatar_weather,
)

from .opportunity_cohort_learning import (
    opportunity_learning,
    build_research_cohorts,
)

from .audit_feature_reconciliation import (
    NUMERIC_FEATURES,
    feature_values,
    compare_historical_features,
    evidence_reconciliation,
)


POLICY_VERSION = "post_race_audit_storage_v1"

SOURCE_MAP = {
    "length": "Length_km",
    "turn_density": "TurnDensity",
    "average_speed": "avg_speed_kmh",
    "brake_intensity": "Brake_intensity",
}

MANIFEST_FILE = "post_race_audit_manifest_v1.csv"

PAYLOAD_FILE = "post_race_audit_payloads_v1.csv"

FORWARD_FILE = "forward_learning_evidence_v2.csv"

MANIFEST_COLUMNS = [
    "AuditID",
    "AuditTimestampUTC",
    "PolicyVersion",
    "race_event_id",
    "RunID",
    "PredictionRowHash",
    "BundleHash",
    "PayloadCount",
    "WorkflowComplete",
    "PromotionGradeConfirmed",
    "BlockersJSON",
    "ManifestRowHash",
]

PAYLOAD_COLUMNS = [
    "AuditID",
    "race_event_id",
    "RunID",
    "PredictionRowHash",
    "AuditType",
    "PayloadJSON",
    "PayloadSHA256",
    "AuditOnly",
]

FORWARD_COLUMNS = [
    "AuditID",
    "race_event_id",
    "RunID",
    "PredictionRowHash",
    "PredictionTimestampUTC",
    "OperationalModel",
    "Pred_GBR",
    "Pred_XGB",
    "Pred_CAT",
    "ActualFastestLap_sec",
    "APE_pct_GBR",
    "APE_pct_XGB",
    "APE_pct_CAT",
    "BestModelsJSON",
    "TimingEvidenceClass",
    "EvidenceClass",
    "PromotionGradeConfirmed",
    "GovernanceEligible",
    "AutoPromotionAllowed",
    "AutoRetrainingAllowed",
    "ForwardRowHash",
]


def require(condition, message):

    if not condition:
        raise ValueError(message)


def digest(value):

    return hashlib.sha256(value).hexdigest()


def clean(value):

    if isinstance(value, dict):

        return {
            str(k): clean(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [clean(v) for v in value]

    if isinstance(value, np.generic):

        return clean(value.item())

    if isinstance(value, pd.Timestamp):

        return value.isoformat()

    if value is pd.NA:
        return None

    if isinstance(value, float):

        if not math.isfinite(value):
            return None

    return value


def canonical_json(value):

    return json.dumps(
        clean(value),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=False
    )


def object_hash(value):

    return digest(
        canonical_json(value).encode("utf-8")
    )


def row_hash(row, hash_column):

    payload = {
        str(k): str(v)
        for k, v in row.items()
        if k != hash_column
    }

    return object_hash(payload)


def load_register(path, columns):

    if not path.exists():

        return pd.DataFrame(
            columns=columns
        )

    frame = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )

    require(
        list(frame.columns) == list(columns),
        f"Schema mismatch: {path.name}"
    )

    return frame


def text_frame(frame):

    # Stable string normalization for hash checks,
    # including after a CSV readback.

    return frame.fillna("").astype(str)


def validate_row_hashes(frame, hash_column):

    for _, row in text_frame(frame).iterrows():

        require(
            row_hash(row.to_dict(), hash_column)
            == row[hash_column],
            f"Stored row hash mismatch: {hash_column}"
        )


def validate_registers(
    manifest,
    payloads,
    forward,
):

    manifest = text_frame(manifest)
    payloads = text_frame(payloads)
    forward = text_frame(forward)

    require(
        list(manifest.columns) == MANIFEST_COLUMNS,
        "Manifest schema mismatch"
    )

    require(
        list(payloads.columns) == PAYLOAD_COLUMNS,
        "Payload schema mismatch"
    )

    require(
        list(forward.columns) == FORWARD_COLUMNS,
        "Forward schema mismatch"
    )

    require(
        manifest["AuditID"].is_unique,
        "Duplicate AuditID"
    )

    require(
        not manifest.duplicated(
            ["race_event_id", "RunID"]
        ).any(),
        "Duplicate event-run audit"
    )

    require(
        not payloads.duplicated(
            ["AuditID", "AuditType"]
        ).any(),
        "Duplicate audit payload"
    )

    require(
        forward["AuditID"].is_unique,
        "Duplicate forward evidence"
    )

    require(
        set(manifest["AuditID"])
        == set(payloads["AuditID"])
        == set(forward["AuditID"]),
        "Audit register linkage mismatch"
    )

    validate_row_hashes(
        manifest, "ManifestRowHash"
    )

    validate_row_hashes(
        forward, "ForwardRowHash"
    )

    for _, item in manifest.iterrows():

        group = payloads.loc[
            payloads["AuditID"].eq(
                item["AuditID"]
            )
        ]

        require(
            len(group) == int(item["PayloadCount"]),
            "Payload count mismatch"
        )

        bundle = {}

        for _, payload in group.iterrows():

            require(
                digest(
                    payload["PayloadJSON"]
                    .encode("utf-8")
                ) == payload["PayloadSHA256"],
                "Audit payload hash mismatch"
            )

            for field in (
                "race_event_id",
                "RunID",
                "PredictionRowHash"
            ):

                require(
                    payload[field] == item[field],
                    "Payload identity mismatch"
                )

            require(
                payload["AuditOnly"] == "1",
                "Non-audit payload detected"
            )

            bundle[payload["AuditType"]] = (
                json.loads(payload["PayloadJSON"])
            )

        require(
            object_hash(bundle)
            == item["BundleHash"],
            "Bundle integrity mismatch"
        )

        linked_forward = forward.loc[
            forward["AuditID"].eq(
                item["AuditID"]
            )
        ].iloc[0]

        for field in (
            "race_event_id",
            "RunID",
            "PredictionRowHash"
        ):

            require(
                linked_forward[field] == item[field],
                "Forward evidence identity mismatch"
            )

        for field in (
            "PromotionGradeConfirmed",
            "GovernanceEligible",
            "AutoPromotionAllowed",
            "AutoRetrainingAllowed"
        ):

            require(
                linked_forward[field] == "0",
                "Unauthorized governance change"
            )

        require(
            item["PromotionGradeConfirmed"] == "0",
            "Unauthorized manifest promotion-grade status"
        )

    return True


def build_qatar_bundle(weather_dir):

    weather_dir = Path(weather_dir)

    overview = read_csv_checked(
        CONFIG.overview_path
    )

    ledger = read_csv_checked(
        CONFIG.prediction_ledger_path
    )

    model_log = read_csv_checked(
        CONFIG.model_log_path
    )

    row = event_row(
        overview, 2026, "qatar"
    )

    numeric = numeric_race_audit(row)

    link = validate_prediction_link(
        row, ledger, model_log
    )

    timing = get_actual_start_timing_summary(
        2026, "qatar", link["RunID"]
    )

    require(
        timing["TimingEvidenceClass"]
        == "actual_start_timing_pass",
        "Timing evidence not passed"
    )

    weather_report_path = (
        weather_dir / "weather_evidence.json"
    )

    weather_report = json.loads(
        weather_report_path.read_text()
    )

    raw_path = (
        weather_dir
        / (
            "open_meteo_"
            + weather_report["SourceSHA256"]
            + ".json"
        )
    )

    weather = build_weather_audit(
        row,
        weather_report_path,
        raw_path,
        link,
        timing
    )

    weather = finalize_qatar_weather(
        weather,
        weather_dir / "track_evidence"
    )

    opportunity = opportunity_learning(
        numeric,
        weather
    )

    cohort_detail, cohort_summary = (
        build_research_cohorts(
            overview, 2026, "qatar"
        )
    )

    registry = read_csv_checked(
        CONFIG.audit_dir
        / "audit_feature_registry.csv"
    )

    registry_state = read_csv_checked(
        CONFIG.audit_dir
        / "audit_feature_registry_state.csv"
    )

    legacy_values = read_csv_checked(
        CONFIG.audit_dir
        / "audit_feature_values.csv"
    )

    forward_register = read_csv_checked(
        CONFIG.audit_dir
        / "forward_learning_register.csv"
    )

    regression = compare_historical_features(
        overview,
        legacy_values,
        SOURCE_MAP
    )

    validated_features = set()

    for feature, group in regression.groupby(
        "FeatureName"
    ):

        if group["Status"].eq("PASS").all():

            validated_features.add(feature)

    require(
        set(NUMERIC_FEATURES)
        == validated_features,
        "Validated feature formulas changed"
    )

    require(
        len(regression) == 333,
        "Historical feature reference count changed"
    )

    population, reconciliation = (
        evidence_reconciliation(
            overview,
            registry,
            registry_state,
            forward_register,
            SOURCE_MAP,
            validated_features,
            2026,
            "qatar"
        )
    )

    features = feature_values(
        row, SOURCE_MAP
    )

    require(
        features["OpportunityUnderestimatedFlag"]
        is None,
        "Unconfirmed legacy feature enabled"
    )

    # Do not silently mark partial research
    # or unconfirmed rules as a full audit PASS.

    audit_status = {
        "realized_forward_evaluation":
            "NUMERIC_VALIDATED",

        "actual_rain_verification":
            "PASS",

        "opportunity_window_learning":
            "RULES_UNCONFIRMED",

        "cohort_audit":
            "RESEARCH_VALIDATED",

        "audit_feature_registry":
            "RECONCILIATION_VALIDATED",

        "forward_evidence_alerting":
            "POLICY_REVIEW_REQUIRED",

        "recordlap_control":
            "PRODUCTION_EVIDENCE_PENDING",
    }

    gate = completion_gate(
        audit_status
    )

    require(
        not gate["WorkflowComplete"],
        "Premature workflow completion"
    )

    bundle = {
        "realized_forward_metrics": {
            "NumericAudit": numeric,
            "PredictionLink": link,
            "TimingEvidence": timing,
        },

        "weather_reliability":
            weather,

        "opportunity_window_learning":
            opportunity,

        "cohort_learning": {
            "Detail":
                cohort_detail.to_dict(
                    orient="records"
                ),

            "Summary":
                cohort_summary.to_dict(
                    orient="records"
                ),

            "LegacySelectionRulesConfirmed":
                False,
        },

        "feature_reconciliation": {
            "QatarFeatures": features,

            "ValidatedFeatures":
                sorted(validated_features),

            "HistoricalRegressionChecks":
                len(regression),

            "RegistryReconciliation":
                reconciliation.to_dict(
                    orient="records"
                ),

            "RegistryUpdated": False,
        },

        "forward_evidence_governance": {
            "EvidenceClass":
                "REALIZED_EVIDENCE_PENDING_GOVERNANCE",

            "ImmutablePredictionVerified": True,

            "ModelLogLinked": True,

            "ActualStartTimingVerified": True,

            "PromotionGradeConfirmed": False,

            "NewPromotionGradeEvidence": 0,

            "AutoPromotionAllowed": False,

            "AutoRetrainingAllowed": False,

            "NewAlertsCreated": 0,
        },

        "completion_gate": {
            "AuditStatus": audit_status,
            **gate
        },
    }

    return clean(bundle), row, link


def make_register_rows(bundle, row, link):

    bundle_hash = object_hash(bundle)

    identity = {
        "PolicyVersion": POLICY_VERSION,

        "race_event_id":
            link["race_event_id"],

        "RunID":
            link["RunID"],

        "PredictionRowHash":
            link["PredictionRowHash"],
    }

    audit_id = object_hash(identity)

    manifest = {
        "AuditID": audit_id,

        "AuditTimestampUTC":
            datetime.now(timezone.utc).isoformat(),

        **identity,

        "BundleHash": bundle_hash,

        "PayloadCount": str(len(bundle)),

        "WorkflowComplete": "0",

        "PromotionGradeConfirmed": "0",

        "BlockersJSON": canonical_json(
            bundle["completion_gate"]["Blockers"]
        ),
    }

    manifest["ManifestRowHash"] = row_hash(
        manifest, "ManifestRowHash"
    )

    payloads = []

    for audit_type, payload in sorted(
        bundle.items()
    ):

        serialized = canonical_json(payload)

        payloads.append({
            "AuditID": audit_id,

            "race_event_id":
                link["race_event_id"],

            "RunID": link["RunID"],

            "PredictionRowHash":
                link["PredictionRowHash"],

            "AuditType": audit_type,

            "PayloadJSON": serialized,

            "PayloadSHA256": digest(
                serialized.encode("utf-8")
            ),

            "AuditOnly": "1",
        })

    numeric = bundle[
        "realized_forward_metrics"
    ]["NumericAudit"]

    metrics = numeric["RaceMetrics"]

    forward = {
        "AuditID": audit_id,

        "race_event_id":
            link["race_event_id"],

        "RunID": link["RunID"],

        "PredictionRowHash":
            link["PredictionRowHash"],

        "PredictionTimestampUTC":
            link["PredictionTimestampUTC"],

        "OperationalModel": "GBR",

        "Pred_GBR":
            f"{float(row['Pred_GBR']):.3f}",

        "Pred_XGB":
            f"{float(row['Pred_XGB']):.3f}",

        "Pred_CAT":
            f"{float(row['Pred_CAT']):.3f}",

        "ActualFastestLap_sec":
            f"{float(row['ActualFastestLap_sec']):.3f}",

        "APE_pct_GBR":
            f"{metrics['APE_pct_GBR']:.3f}",

        "APE_pct_XGB":
            f"{metrics['APE_pct_XGB']:.3f}",

        "APE_pct_CAT":
            f"{metrics['APE_pct_CAT']:.3f}",

        "BestModelsJSON":
            canonical_json(numeric["BestModels"]),

        "TimingEvidenceClass":
            bundle["realized_forward_metrics"]
            ["TimingEvidence"]["TimingEvidenceClass"],

        "EvidenceClass":
            "REALIZED_EVIDENCE_PENDING_GOVERNANCE",

        "PromotionGradeConfirmed": "0",

        "GovernanceEligible": "0",

        "AutoPromotionAllowed": "0",

        "AutoRetrainingAllowed": "0",
    }

    forward["ForwardRowHash"] = row_hash(
        forward, "ForwardRowHash"
    )

    return manifest, payloads, forward


def append_rows(frame, rows):

    new = pd.DataFrame(
        rows, columns=frame.columns
    )

    return text_frame(
        pd.concat(
            [frame, new],
            ignore_index=True
        )
    )


@transactional
def store_qatar_post_race_audits(
    weather_dir
):

    bundle, row, link = build_qatar_bundle(
        weather_dir
    )

    manifest_path = (
        CONFIG.audit_dir / MANIFEST_FILE
    )

    payload_path = (
        CONFIG.audit_dir / PAYLOAD_FILE
    )

    forward_path = (
        CONFIG.audit_dir / FORWARD_FILE
    )

    manifest = load_register(
        manifest_path, MANIFEST_COLUMNS
    )

    payloads = load_register(
        payload_path, PAYLOAD_COLUMNS
    )

    forward = load_register(
        forward_path, FORWARD_COLUMNS
    )

    validate_registers(
        manifest, payloads, forward
    )

    new_manifest, new_payloads, new_forward = (
        make_register_rows(
            bundle, row, link
        )
    )

    audit_id = new_manifest["AuditID"]

    existing = manifest.loc[
        manifest["AuditID"].eq(audit_id)
    ]

    if not existing.empty:

        require(
            len(existing) == 1,
            "Duplicate audit identity"
        )

        require(
            existing.iloc[0]["BundleHash"]
            == new_manifest["BundleHash"],
            "Existing audit differs from current evidence"
        )

        return {
            "AuditID": audit_id,
            "Idempotent": True,
            "RecordsAdded": 0,
            "WorkflowComplete": False,
            "PromotionGradeConfirmed": False,
        }

    next_manifest = append_rows(
        manifest, [new_manifest]
    )

    next_payloads = append_rows(
        payloads, new_payloads
    )

    next_forward = append_rows(
        forward, [new_forward]
    )

    validate_registers(
        next_manifest,
        next_payloads,
        next_forward
    )

    def frame_validator(expected):

        expected = text_frame(expected)

        def validate(observed):

            pd.testing.assert_frame_equal(
                text_frame(observed)
                .reset_index(drop=True),

                expected.reset_index(drop=True),

                check_dtype=False,
                check_exact=True
            )

            return True

        return validate

    safe_commit_many(
        {
            manifest_path: next_manifest,
            payload_path: next_payloads,
            forward_path: next_forward,
        },

        validators={
            manifest_path:
                frame_validator(next_manifest),

            payload_path:
                frame_validator(next_payloads),

            forward_path:
                frame_validator(next_forward),
        },

        backup_dir=CONFIG.backup_dir
    )

    observed_manifest = load_register(
        manifest_path, MANIFEST_COLUMNS
    )

    observed_payloads = load_register(
        payload_path, PAYLOAD_COLUMNS
    )

    observed_forward = load_register(
        forward_path, FORWARD_COLUMNS
    )

    validate_registers(
        observed_manifest,
        observed_payloads,
        observed_forward
    )

    # Existing rows must remain identical.

    for old, current in (
        (manifest, observed_manifest),
        (payloads, observed_payloads),
        (forward, observed_forward),
    ):

        pd.testing.assert_frame_equal(
            text_frame(old)
            .reset_index(drop=True),

            text_frame(
                current.iloc[:len(old)]
            ).reset_index(drop=True),

            check_dtype=False,
            check_exact=True
        )

    return {
        "AuditID": audit_id,
        "BundleHash": new_manifest["BundleHash"],
        "Idempotent": False,
        "ManifestRowsAdded": 1,
        "PayloadRowsAdded": len(new_payloads),
        "ForwardRowsAdded": 1,
        "WorkflowComplete": False,
        "PromotionGradeConfirmed": False,
        "Blockers": bundle["completion_gate"]["Blockers"],
    }
