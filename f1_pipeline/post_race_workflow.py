
"""Generic post-race orchestration, governance G01-G12.

The event identity is dynamic.

Reviewed evidence is supplied through event-specific adapters.
Unknown or unavailable evidence remains an explicit blocker.

Evaluation completion is independent of promotion eligibility.
No automatic promotion, retraining or historical feature changes.

The revision register is append-only.
"""

from datetime import datetime, timezone
from pathlib import Path

import hashlib
import json
import math

import numpy as np
import pandas as pd

from .config import CONFIG

from .io import (
    read_csv_checked,
    safe_commit_many,
)

from .storage_transactions import transactional

from .evaluation import (
    evaluate_race,
    get_actual_start_timing_summary,
)

from .event_circuits import resolve_event_circuit

from .post_race_recordlap import (
    update_recordlap_after_race,
)

from .post_race_audits import (
    event_row,
    numeric_race_audit,
    validate_prediction_link,
    completion_gate,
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
    transition_alert,
)

from .weather_reliability import build_weather_audit

from .post_race_audit_storage import (
    canonical_json,
    object_hash,
    row_hash,
    text_frame,
    load_register,
    SOURCE_MAP,
)


POLICY_VERSION = "post_race_governance_g01_g12_v1"

REGISTER_FILE = "post_race_workflow_revisions_v1.csv"

REGISTER_COLUMNS = [
    "RevisionID",
    "RevisionNumber",
    "PreviousRevisionHash",
    "RecordedAtUTC",
    "PolicyVersion",
    "race_event_id",
    "RunID",
    "PredictionRowHash",
    "BundleHash",
    "BundleJSON",
    "WorkflowComplete",
    "PromotionGradeConfirmed",
    "RevisionRowHash",
]


def require(condition, message):

    if not condition:
        raise ValueError(message)


def digest(raw):

    return hashlib.sha256(raw).hexdigest()


def read_event_context(year, gp_slug):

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
        overview, year, gp_slug
    )

    link = validate_prediction_link(
        row, ledger, model_log
    )

    timing = get_actual_start_timing_summary(
        year,
        gp_slug,
        link["RunID"],
    )

    return overview, row, link, timing


def meteorological_evidence(
    row,
    link,
    timing,
    evidence_dir,
):

    evidence_dir = Path(evidence_dir)

    report_path = (
        evidence_dir / "weather_evidence.json"
    )

    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    raw_path = evidence_dir / (
        "open_meteo_"
        + report["SourceSHA256"]
        + ".json"
    )

    return build_weather_audit(
        row,
        report_path,
        raw_path,
        link,
        timing,
    )


def validate_weather_result(
    result,
    row,
    link,
):

    for key in (
        "race_event_id",
        "RunID",
        "PredictionRowHash",
    ):

        require(
            result[key] == link[key],
            "Weather evidence identity mismatch"
        )

    require(
        result.get("AuditOnly") == 1,
        "Weather evidence must be audit-only"
    )

    require(
        result.get("OperationalUseAllowed") == 0,
        "Weather operational use forbidden"
    )

    forecast_mapping = {
        "R_rain_sum":
            "R_rain_sum_forecast",

        "R_airtemp_mean":
            "R_airtemp_mean_forecast",

        "R_airtemp_max":
            "R_airtemp_max_forecast",

        "R_humidity_mean":
            "R_humidity_mean_forecast",
    }

    for original, forecast in forecast_mapping.items():

        require(
            math.isclose(
                float(row[original]),
                float(result[forecast]),
                abs_tol=1e-9,
                rel_tol=0,
            ),
            "Immutable forecast mismatch"
        )

    require(
        result.get("RainForecastReliabilityScore")
        is None,
        "Unapproved reliability score"
    )

    require(
        result.get("WetPaceReliabilityScore")
        is None,
        "Unapproved wet-pace score"
    )

    require(
        result.get("WetPenaltyMultiplier")
        is None,
        "Unapproved weather penalty"
    )

    return validate_weather_consistency(
        result
    )


def weather_is_complete(result):

    return bool(
        result.get("MeteorologicalVerification")
        == "SOURCE_RECONSTRUCTION_VALIDATED"

        and result.get("ClassificationApproved")
        is True

        and result.get("RaceConditionRealized")
        not in {None, "", "UNCONFIRMED"}

        and result.get("FastestLapCondition")
        not in {None, "", "UNCONFIRMED"}

        and result.get("RainPaceRelevantFlag")
        in {0, 1}
    )


def pending_weather(link):

    return {
        "race_event_id": link["race_event_id"],
        "RunID": link["RunID"],
        "PredictionRowHash":
            link["PredictionRowHash"],

        "RaceConditionRealized": "UNCONFIRMED",
        "FastestLapCondition": "UNCONFIRMED",
        "RainPaceRelevantFlag": None,

        "ClassificationApproved": False,

        "MeteorologicalVerification":
            "MISSING_EVIDENCE",

        "OperationalUseAllowed": 0,
        "AuditOnly": 1,
    }


def registry_monitoring(
    overview,
    row,
    year,
    gp_slug,
):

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
        SOURCE_MAP,
    )

    validated = {
        feature

        for feature, group
        in regression.groupby("FeatureName")

        if group["Status"].eq("PASS").all()
    }

    require(
        set(NUMERIC_FEATURES) == validated,
        "Previously validated feature formula changed"
    )

    _, reconciliation = evidence_reconciliation(
        overview,
        registry,
        registry_state,
        forward_register,
        SOURCE_MAP,
        validated,
        year,
        gp_slug,
    )

    features = feature_values(
        row, SOURCE_MAP
    )

    require(
        features["OpportunityUnderestimatedFlag"]
        is None,
        "Unapproved opportunity feature enabled"
    )

    require(
        reconciliation["AutoPromotionAllowed"]
        .eq(0).all(),
        "Automatic feature promotion forbidden"
    )

    return {
        "FeatureValues": features,

        "ValidatedFeatures":
            sorted(validated),

        "HistoricalRegressionChecks":
            len(regression),

        "RegistryReconciliation":
            reconciliation.to_dict(
                orient="records"
            ),

        "RegistryUpdated": False,

        "EvidenceCountsStatus":
            "RECONCILIATION_PREVIEW",

        "OperationalFeatureChangeAllowed": 0,

        "AuditOnly": 1,
    }


def record_control(
    year,
    gp_slug,
    row,
    link,
    official_evidence=None,
):

    circuit_info = read_csv_checked(
        CONFIG.circuit_info_path
    )

    reference, reference_slug, layout = (
        resolve_event_circuit(
            year,
            gp_slug,
            circuit_info,
        )
    )

    require(
        layout is not None
        and str(layout)
        == str(row["CircuitLayoutSlug"]),
        "Circuit layout mismatch"
    )

    record = float(reference["RecordLap_sec"])

    actual = float(row["ActualFastestLap_sec"])

    require(
        math.isfinite(record)
        and math.isfinite(actual)
        and record > 0
        and actual > 0,
        "Invalid record or actual lap"
    )

    # A non-record result cannot trigger an update.
    # This is recorded as a conservative no-change
    # assessment in the workflow revision.

    if actual >= record:

        return {
            "Status": "PASS",
            "Decision": "NO_CHANGE",

            "CircuitReferenceSlug":
                str(reference_slug),

            "CircuitLayoutSlug":
                str(layout),

            "PreviousRecordLap_sec": record,

            "ActualFastestLap_sec": actual,

            "NewRecordLap_sec": record,

            "OfficialRecordUpdatePerformed":
                False,

            "HistoricalInputsChanged": 0,

            "EvidenceBasis":
                "evaluated_actual_not_faster_than_reference",
        }

    # G08: an actual faster than the existing
    # record requires separately verified evidence.

    if official_evidence is None:

        return {
            "Status": "OFFICIAL_EVIDENCE_REQUIRED",
            "Decision": "UPDATE_BLOCKED",

            "PreviousRecordLap_sec": record,

            "ActualFastestLap_sec": actual,

            "NewRecordLap_sec": record,

            "HistoricalInputsChanged": 0,
        }

    for field in (
        "race_event_id",
        "RunID",
        "PredictionRowHash",
    ):

        require(
            official_evidence[field] == link[field],
            "Official record evidence identity mismatch"
        )

    require(
        official_evidence.get("VerificationApproved")
        is True,
        "Official source verification not approved"
    )

    require(
        str(official_evidence["VerifiedLayoutSlug"])
        == str(layout),
        "Verified record layout mismatch"
    )

    require(
        math.isclose(
            float(official_evidence["OfficialActual_sec"]),
            actual,
            rel_tol=0,
            abs_tol=0.000001,
        ),
        "Official actual differs from stored actual"
    )

    source_file = Path(
        official_evidence["SourceFile"]
    )

    require(
        digest(source_file.read_bytes())
        == official_evidence["SourceSHA256"],
        "Official evidence bytes changed"
    )

    result = update_recordlap_after_race(
        year,
        gp_slug,

        official_actual_sec=actual,

        official_source=
            official_evidence["SourceURL"],

        source_sha256=
            official_evidence["SourceSHA256"],

        source_verified_at_utc=
            official_evidence["VerifiedAtUTC"],

        verified_layout_slug=
            official_evidence["VerifiedLayoutSlug"],
    )

    require(
        result["Decision"] in {
            "UPDATED", "NO_CHANGE"
        },
        "Unexpected record decision"
    )

    require(
        result["HistoricalInputsChanged"] == 0,
        "Historical inputs changed"
    )

    return {
        "Status": "PASS",
        **result,
        "OfficialRecordUpdatePerformed":
            result["Decision"] == "UPDATED",
    }


def alert_assessment(
    *,
    approved_transitions=(),
    existing_alert_ids=(),
    link,
):

    alerts = []

    known = set(existing_alert_ids)

    for transition in approved_transitions:

        require(
            transition.get("Approved") is True,
            "Unapproved evidence transition"
        )

        alert = transition_alert(
            transition["FeatureName"],
            transition["PreviousStatus"],
            transition["NewStatus"],
            link["race_event_id"],
            link["RunID"],

            approved_transition=True,

            existing_alert_ids=known,
        )

        if alert is not None:

            known.add(alert["AlertID"])
            alerts.append(alert)

    return {
        "Status": "PASS",

        "ApprovedTransitionsReviewed":
            len(approved_transitions),

        "Alerts": alerts,

        "AlertsCreated": len(alerts),

        "AutomaticStatusUpgrade": False,

        "AutoPromotionAllowed": False,

        "AutoRetrainingAllowed": False,
    }


def validate_revisions(frame):

    frame = text_frame(frame)

    require(
        list(frame.columns)
        == REGISTER_COLUMNS,
        "Revision schema mismatch"
    )

    require(
        frame["RevisionID"].is_unique,
        "Duplicate revision identity"
    )

    for (event_id, run_id), group in frame.groupby(
        ["race_event_id", "RunID"],
        sort=False,
    ):

        previous = ""

        for expected_number, (_, row) in enumerate(
            group.iterrows(),
            start=1,
        ):

            require(
                int(row["RevisionNumber"])
                == expected_number,
                "Invalid revision sequence"
            )

            require(
                row["PreviousRevisionHash"]
                == previous,
                "Revision hash chain broken"
            )

            require(
                row_hash(
                    row.to_dict(),
                    "RevisionRowHash"
                )
                == row["RevisionRowHash"],
                "Revision row hash mismatch"
            )

            bundle = json.loads(
                row["BundleJSON"]
            )

            require(
                object_hash(bundle)
                == row["BundleHash"],
                "Revision bundle hash mismatch"
            )

            for field in (
                "race_event_id",
                "RunID",
                "PredictionRowHash",
            ):

                require(
                    bundle["PredictionLink"][field]
                    == row[field],
                    "Revision bundle identity mismatch"
                )

            gate = bundle["CompletionGate"]

            calculated = completion_gate(
                bundle["AuditStatus"]
            )

            require(
                gate == calculated,
                "Completion gate not reproducible"
            )

            require(
                row["WorkflowComplete"]
                == str(
                    int(gate["WorkflowComplete"])
                ),
                "Invalid completion flag"
            )

            require(
                row["PromotionGradeConfirmed"]
                == "0",
                "Unauthorized promotion-grade certification"
            )

            require(
                bundle["ForwardEvidence"]
                ["PromotionGradeConfirmed"]
                is False,
                "Unauthorized forward evidence"
            )

            require(
                bundle["ForwardEvidence"]
                ["GovernanceEligible"]
                is False,
                "Unauthorized governance eligibility"
            )

            previous = row["RevisionRowHash"]

    return True


def append_revision(bundle, link):

    path = CONFIG.audit_dir / REGISTER_FILE

    existing = load_register(
        path,
        REGISTER_COLUMNS,
    )

    validate_revisions(existing)

    group = existing.loc[
        existing["race_event_id"].eq(
            link["race_event_id"]
        )
        & existing["RunID"].eq(
            link["RunID"]
        )
    ]

    bundle_hash = object_hash(bundle)

    if not group.empty:

        last = group.iloc[-1]

        require(
            last["PredictionRowHash"]
            == link["PredictionRowHash"],
            "Immutable prediction identity changed"
        )

        if last["BundleHash"] == bundle_hash:

            return {
                "RevisionID": last["RevisionID"],
                "RevisionNumber":
                    int(last["RevisionNumber"]),

                "BundleHash": bundle_hash,

                "Idempotent": True,

                "RecordsAdded": 0,
            }

        previous = last["RevisionRowHash"]

        number = (
            int(last["RevisionNumber"]) + 1
        )

    else:

        previous = ""
        number = 1

    identity = {
        "PolicyVersion": POLICY_VERSION,

        "race_event_id":
            link["race_event_id"],

        "RunID": link["RunID"],

        "PredictionRowHash":
            link["PredictionRowHash"],

        "RevisionNumber": str(number),

        "PreviousRevisionHash": previous,

        "BundleHash": bundle_hash,
    }

    new_row = {
        "RevisionID": object_hash(identity),

        **identity,

        "RecordedAtUTC":
            datetime.now(timezone.utc).isoformat(),

        "BundleJSON": canonical_json(bundle),

        "WorkflowComplete":
            str(int(
                bundle["CompletionGate"]
                ["WorkflowComplete"]
            )),

        "PromotionGradeConfirmed": "0",
    }

    new_row["RevisionRowHash"] = row_hash(
        new_row,
        "RevisionRowHash",
    )

    candidate = text_frame(
        pd.concat(
            [
                existing,
                pd.DataFrame(
                    [new_row],
                    columns=REGISTER_COLUMNS,
                )
            ],
            ignore_index=True,
        )
    )

    validate_revisions(candidate)

    def validator(observed):

        pd.testing.assert_frame_equal(
            text_frame(observed)
            .reset_index(drop=True),

            candidate.reset_index(drop=True),

            check_dtype=False,
            check_exact=True,
        )

        return validate_revisions(observed)

    safe_commit_many(
        {path: candidate},

        validators={
            path: validator
        },

        backup_dir=CONFIG.backup_dir,
    )

    observed = load_register(
        path,
        REGISTER_COLUMNS,
    )

    validate_revisions(observed)

    pd.testing.assert_frame_equal(
        observed.iloc[:len(existing)]
        .reset_index(drop=True),

        existing.reset_index(drop=True),

        check_dtype=False,
        check_exact=True,
    )

    return {
        "RevisionID": new_row["RevisionID"],
        "RevisionNumber": number,
        "BundleHash": bundle_hash,
        "Idempotent": False,
        "RecordsAdded": 1,
    }


@transactional
def evaluate_post_race(
    year,
    gp_slug,
    actual_fastest_lap_sec,
    *,
    weather_evidence_dir=None,
    reviewed_weather_adapter=None,
    official_record_evidence=None,
    approved_alert_transitions=(),
):

    year = int(year)
    gp_slug = str(gp_slug).strip()

    if reviewed_weather_adapter is not None:

        raise ValueError(
            "Caller-supplied weather adapters forbidden"
        )

    actual = float(actual_fastest_lap_sec)

    require(
        math.isfinite(actual)
        and actual > 0,
        "Invalid actual fastest lap"
    )

    initial_overview = read_csv_checked(
        CONFIG.overview_path
    )

    initial = event_row(
        initial_overview,
        year,
        gp_slug,
    )

    status = str(initial["RaceStatus"])

    if status == "predicted":

        evaluate_race(
            year,
            gp_slug,
            actual,
        )

    elif status == "evaluated":

        require(
            math.isclose(
                float(initial["ActualFastestLap_sec"]),
                actual,
                abs_tol=0.000001,
                rel_tol=0,
            ),
            "Actual correction requires separate workflow"
        )

    else:

        raise ValueError(
            "Event must be predicted or evaluated"
        )

    overview, row, link, timing = (
        read_event_context(
            year, gp_slug
        )
    )

    numeric = numeric_race_audit(row)

    realized_complete = bool(
        link["ImmutablePredictionVerified"]

        and link["ModelLogLinked"]

        and timing["TimingEvidenceClass"]
        == "actual_start_timing_pass"
    )

    previous_revision = latest_workflow_revision(
        year,
        gp_slug,
        run_id=link["RunID"],
    )

    previous_bundle = (
        previous_revision["Bundle"]
        if previous_revision is not None
        else None
    )

    if previous_bundle is not None:

        require(
            previous_revision["PredictionRowHash"]
            == link["PredictionRowHash"],
            "Previous workflow prediction mismatch"
        )

    weather = pending_weather(link)

    if (
        previous_bundle is not None
        and weather_evidence_dir is None
        and realized_complete
    ):

        prior_weather = previous_bundle[
            "WeatherReliability"
        ]

        if weather_is_complete(prior_weather):

            weather = validate_weather_result(
                prior_weather,
                row,
                link,
            )

    if (
        weather_evidence_dir is not None

        and realized_complete

        and not weather_is_complete(weather)
    ):

        try:

            weather = acquire_weather_transactionally(
                row,

                link,

                timing,

                weather_evidence_dir,

                year,

                gp_slug,
            )

        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
        ) as exc:

            weather = pending_weather(link)

            weather["CollectionStatus"] = (
                "ADDITIONAL_EVIDENCE_REQUIRED"
            )

            weather["CollectionDetail"] = (
                str(exc)
            )

    if (
        previous_bundle is not None
        and realized_complete
    ):

        prior_weather = previous_bundle[
            "WeatherReliability"
        ]

        if (
            weather_is_complete(prior_weather)

            and not weather_is_complete(weather)
        ):

            weather = validate_weather_result(
                prior_weather,
                row,
                link,
            )

    if weather_is_complete(weather):

        require(
            verify_source_refs(
                weather.get(
                    "SourceArchiveReferences",
                    [],
                ),

                link,
            ),

            "Completed weather lacks archived sources"
        )

    opportunity = opportunity_learning(
        numeric,
        weather,
    )

    detail, summary = build_research_cohorts(
        overview,
        year,
        gp_slug,
    )

    feature_audit = registry_monitoring(
        overview,
        row,
        year,
        gp_slug,
    )

    existing = load_register(
        CONFIG.audit_dir / REGISTER_FILE,
        REGISTER_COLUMNS,
    )

    validate_revisions(existing)

    existing_alert_ids = set()

    for raw_bundle in existing["BundleJSON"]:

        stored_bundle = json.loads(raw_bundle)

        for alert in stored_bundle.get(
            "ForwardEvidenceAlerting", {}
        ).get("Alerts", []):

            existing_alert_ids.add(
                alert["AlertID"]
            )

    verified_approvals = verify_alert_transitions(
        approved_alert_transitions,

        link,

        feature_audit,
    )

    alerts = alert_assessment(
        approved_transitions=
            approved_alert_transitions,

        existing_alert_ids=existing_alert_ids,

        link=link,
    )

    approvals_by_hash = {

        object_hash(item): item

        for item in verified_approvals
    }

    if previous_bundle is not None:

        for item in previous_bundle.get(
            "ForwardEvidenceAlerting", {}
        ).get("VerifiedApprovals", []):

            approvals_by_hash[
                object_hash(item)
            ] = item

    alerts["VerifiedApprovals"] = [

        approvals_by_hash[key]

        for key in sorted(approvals_by_hash)
    ]

    if previous_bundle is not None:

        previous_alerts = previous_bundle.get(
            "ForwardEvidenceAlerting", {}
        )

        combined_alerts = {
            item["AlertID"]: item

            for item in previous_alerts.get(
                "Alerts", []
            )
        }

        for item in alerts["Alerts"]:

            combined_alerts[
                item["AlertID"]
            ] = item

        alerts["Alerts"] = list(
            combined_alerts.values()
        )

        alerts["AlertsCreated"] = len(
            combined_alerts
        )

        alerts["ApprovedTransitionsReviewed"] = max(
            int(previous_alerts.get(
                "ApprovedTransitionsReviewed", 0
            )),

            int(alerts[
                "ApprovedTransitionsReviewed"
            ]),
        )

    prior_record = (
        previous_bundle.get("RecordLapControl")
        if previous_bundle is not None
        else None
    )

    if (
        prior_record is not None
        and prior_record.get("Status") == "PASS"
        and prior_record.get("Decision") == "UPDATED"
    ):

        require(
            float(prior_record["ActualFastestLap_sec"])
            == float(row["ActualFastestLap_sec"]),
            "Stored record decision actual mismatch"
        )

        circuit_info = read_csv_checked(
            CONFIG.circuit_info_path
        )

        reference, reference_slug, layout = (
            resolve_event_circuit(
                year,
                gp_slug,
                circuit_info,
            )
        )

        require(
            str(layout)
            == str(row["CircuitLayoutSlug"]),
            "Stored record circuit layout mismatch"
        )

        require(
            float(reference["RecordLap_sec"])
            <= float(prior_record["NewRecordLap_sec"]),
            "Central record conflicts with previous update"
        )

        # A subsequently faster circuit record is
        # allowed, but the historical update decision
        # remains immutable.

        require(
            verify_source_refs(
                prior_record.get(
                    "SourceArchiveReferences",
                    [],
                ),

                link,
            ),

            "Previous record source missing"
        )

        if official_record_evidence is not None:

            require(
                official_record_evidence.get(
                    "Approval"
                )

                == prior_record.get(
                    "VerifiedApproval"
                ),

                "Conflicting record approval on retry"
            )

        record = dict(prior_record)

    else:

        if official_record_evidence is None:

            record = record_control(
                year,

                gp_slug,

                row,

                link,

                None,
            )

        else:

            raw, approved = verify_official_document(
                official_record_evidence,

                row,

                link,
            )

            refs = store_sources(
                link,

                {
                    "official_record_"

                    + approved["SourceSHA256"]

                    + ".pdf": raw,
                },
            )

            with TemporaryDirectory(
                prefix="f1_verified_record_"
            ) as directory:

                source_path = (
                    Path(directory)

                    / "official_record.pdf"
                )

                source_path.write_bytes(
                    raw
                )

                verified = {

                    **official_record_evidence,

                    "race_event_id":
                        link["race_event_id"],

                    "RunID":
                        link["RunID"],

                    "PredictionRowHash":
                        link["PredictionRowHash"],

                    "SourceFile":
                        str(source_path),

                    "VerifiedAtUTC":
                        approved["ApprovedAtUTC"],

                    "VerificationApproved":
                        True,
                }

                record = record_control(
                    year,

                    gp_slug,

                    row,

                    link,

                    verified,
                )

            record["VerifiedApproval"] = (
                official_record_evidence["Approval"]
            )

            record["SourceArchiveReferences"] = (
                refs
            )

    audit_status = {
        "realized_forward_evaluation":
            "PASS"
            if realized_complete
            else "TIMING_EVIDENCE_REQUIRED",

        "actual_rain_verification":
            "PASS"
            if weather_is_complete(weather)
            else "WEATHER_EVIDENCE_REQUIRED",

        # G03: descriptive learning is the approved
        # policy, not an unconfirmed legacy label.

        "opportunity_window_learning":
            "PASS",

        # G04: approved versioned research cohorts.

        "cohort_audit":
            "PASS",

        # G05-G06: validated numeric monitoring,
        # undefined unapproved classification retained.

        "audit_feature_registry":
            "PASS",

        # G07: reviewed transitions only.

        "forward_evidence_alerting":
            alerts["Status"],

        "recordlap_control":
            record["Status"],
    }

    gate = completion_gate(
        audit_status
    )

    bundle = {
        "PolicyVersion": POLICY_VERSION,

        "PredictionLink": link,

        "NumericAudit": numeric,

        "TimingEvidence": timing,

        "WeatherReliability": weather,

        "OpportunityLearning": opportunity,

        "CohortLearning": {
            "Detail":
                detail.to_dict(
                    orient="records"
                ),

            "Summary":
                summary.to_dict(
                    orient="records"
                ),

            "LegacySelectionRulesConfirmed":
                False,

            "OperationalUseAllowed": 0,
        },

        "FeatureMonitoring":
            feature_audit,

        "ForwardEvidence": {
            "EvidenceClass":
                "REALIZED_EVIDENCE_GOVERNANCE_REVIEW_REQUIRED",

            "PromotionGradeConfirmed": False,

            "GovernanceEligible": False,

            "AutoPromotionAllowed": False,

            "AutoRetrainingAllowed": False,
        },

        "ForwardEvidenceAlerting":
            alerts,

        "RecordLapControl":
            record,

        "AuditStatus":
            audit_status,

        "CompletionGate":
            gate,
    }

    stored = append_revision(
        bundle, link
    )

    return {
        "race_event_id":
            link["race_event_id"],

        "RunID": link["RunID"],

        "PredictionRowHash":
            link["PredictionRowHash"],

        "RaceStatus": "evaluated",

        "OperationalModel": "GBR",

        "WorkflowComplete":
            gate["WorkflowComplete"],

        "PromotionGradeConfirmed": False,

        "AutoPromotionAllowed": False,

        "AutoRetrainingAllowed": False,

        "Blockers": gate["Blockers"],

        "AuditStatus": audit_status,

        "RecordLapControl": record,

        "Revision": stored,
    }


def latest_workflow_revision(
    year,
    gp_slug,
    *,
    run_id=None,
):

    frame = load_register(
        CONFIG.audit_dir / REGISTER_FILE,
        REGISTER_COLUMNS,
    )

    validate_revisions(frame)

    event_id = (
        f"{int(year)}_{str(gp_slug).strip()}"
    )

    selected = frame.loc[
        frame["race_event_id"].eq(event_id)
    ]

    if run_id is not None:

        selected = selected.loc[
            selected["RunID"].eq(str(run_id))
        ]

    if selected.empty:
        return None

    require(
        selected["RunID"].nunique() == 1,
        "Multiple immutable runs for workflow event"
    )

    # Revisions are stored append-only and their
    # sequence/hash chain was validated above.

    row = selected.iloc[-1]

    bundle = json.loads(
        row["BundleJSON"]
    )

    return {
        "RevisionID": row["RevisionID"],

        "RevisionNumber":
            int(row["RevisionNumber"]),

        "BundleHash": row["BundleHash"],

        "RecordedAtUTC": row["RecordedAtUTC"],

        "RunID": row["RunID"],

        "PredictionRowHash":
            row["PredictionRowHash"],

        "Bundle": bundle,
    }


def get_post_race_workflow_status(
    year,
    gp_slug,
):

    overview = read_csv_checked(
        CONFIG.overview_path
    )

    row = event_row(
        overview,
        year,
        gp_slug,
    )

    status = str(row["RaceStatus"])

    revision = latest_workflow_revision(
        year,
        gp_slug,
    )

    result = {
        "RaceStatus": status,

        "WorkflowComplete": False,

        "PromotionGradeConfirmed": False,

        "AuditStatus": {},

        "Blockers": [],

        "RevisionNumber": None,

        "RecordLapControl": None,

        "RevisionID": None,
    }

    if revision is None:

        result["Blockers"] = [
            "POST_RACE_WORKFLOW_NOT_RECORDED"
        ]

        return result

    # A revision must still link to the current
    # immutable ledger, not merely have a valid hash.

    _, current_row, link, timing = (
        read_event_context(
            year,
            gp_slug,
        )
    )

    require(
        revision["RunID"] == link["RunID"],
        "Stored revision RunID mismatch"
    )

    require(
        revision["PredictionRowHash"]
        == link["PredictionRowHash"],
        "Stored revision prediction hash mismatch"
    )

    bundle = revision["Bundle"]

    stored_weather = bundle[
        "WeatherReliability"
    ]

    if weather_is_complete(stored_weather):

        require(
            verify_source_refs(
                stored_weather.get(
                    "SourceArchiveReferences",
                    [],
                ),

                link,
            ),

            "Stored weather source evidence missing"
        )

    stored_record = bundle[
        "RecordLapControl"
    ]

    if stored_record.get("Decision") == "UPDATED":

        require(
            verify_source_refs(
                stored_record.get(
                    "SourceArchiveReferences",
                    [],
                ),

                link,
            ),

            "Stored official record source missing"
        )

    gate = completion_gate(
        bundle["AuditStatus"]
    )

    require(
        gate == bundle["CompletionGate"],
        "Stored completion gate mismatch"
    )

    result.update({
        "WorkflowComplete": bool(
            status == "evaluated"
            and gate["WorkflowComplete"]
            and timing["TimingEvidenceClass"]
            == "actual_start_timing_pass"
        ),

        "AuditStatus":
            bundle["AuditStatus"],

        "Blockers":
            list(gate["Blockers"]),

        "RevisionNumber":
            revision["RevisionNumber"],

        "RevisionID":
            revision["RevisionID"],

        "RecordedAtUTC":
            revision["RecordedAtUTC"],

        "RecordLapControl":
            bundle["RecordLapControl"],

        "WeatherReliability":
            bundle["WeatherReliability"],
    })

    if status != "evaluated":

        result["Blockers"].append(
            "LIFECYCLE_NOT_EVALUATED"
        )

    if timing["TimingEvidenceClass"] != (
        "actual_start_timing_pass"
    ):

        if "realized_forward_evaluation" not in (
            result["Blockers"]
        ):

            result["Blockers"].append(
                "realized_forward_evaluation"
            )

    return result


from .evidence_security import (
    validate_alert_transitions,
    validate_weather_consistency,
    validate_record_source,
    EvidenceRequired,
)

from .generic_weather_evidence import (
    collect_generic_weather,
)

from .weather_track_classification import (
    finalize_qatar_weather,
)


from tempfile import TemporaryDirectory

from .evidence_authorization import (
    verify_alert_transitions,
    verify_official_document,
)

from .source_evidence_archive import (
    store_sources,
    verify_source_refs,
    collect_json_files,
)

from .readiness import (
    validate_frozen_input_integrity,
)


def canonical_weather_row(
    row,
    year,
    gp_slug,
):

    test = read_csv_checked(
        CONFIG.test_path
    )

    test_row = event_row(
        test, year, gp_slug
    )

    integrity = validate_frozen_input_integrity(
        test_row,
        row,
    )

    require(
        integrity.ok,

        integrity.detail
    )

    result = row.copy()

    for field in (
        "Latitude",
        "Longitude",
        "R_window_start_utc",
        "R_window_end_utc",
    ):

        first = result.get(
            field
        )

        second = test_row.get(
            field
        )

        if pd.notna(first) and pd.notna(second):

            if field in {
                "Latitude",
                "Longitude",
            }:

                require(
                    abs(
                        float(first)
                        - float(second)
                    ) < 1e-9,

                    "Frozen coordinate mismatch"
                )

            else:

                require(
                    pd.Timestamp(first)
                    == pd.Timestamp(second),

                    "Frozen race window mismatch"
                )

        elif pd.isna(first):

            require(
                pd.notna(second),

                "Missing canonical weather field: "
                + field
            )

            result[field] = second

    return result


def acquire_weather_transactionally(
    row,
    link,
    timing,
    folder,
    year,
    gp_slug,
):

    folder = Path(folder)

    if (
        link["race_event_id"] == "2026_qatar"

        and (
            folder
            / "weather_evidence.json"
        ).is_file()

        and (
            folder
            / "track_evidence"
        ).is_dir()
    ):

        result = meteorological_evidence(
            row,
            link,
            timing,
            folder,
        )

        result = finalize_qatar_weather(
            result,

            folder / "track_evidence",
        )

        source_bytes = collect_json_files(
            folder
        )

    else:

        # No direct writes into persistent state.
        # API responses are first collected in a
        # temporary directory.

        with TemporaryDirectory(
            prefix="f1_weather_sources_"
        ) as directory:

            temporary = Path(directory)

            result = collect_generic_weather(
                canonical_weather_row(
                    row,
                    year,
                    gp_slug,
                ),

                link,

                timing,

                temporary,
            )

            source_bytes = collect_json_files(
                temporary
            )

    result = validate_weather_result(
        result,

        row,

        link,
    )

    refs = store_sources(
        link,

        source_bytes,
    )

    require(
        bool(refs),

        "No original source bytes archived"
    )

    result["SourceArchiveReferences"] = (
        refs
    )

    return result
