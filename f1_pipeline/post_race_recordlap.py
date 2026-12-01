
"""Post-race circuit record update.

Only the central circuit reference and the
append-only record audit may be changed.

Historical prediction inputs must remain immutable.
"""

from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math

import pandas as pd

from .config import CONFIG

from .io import (
    read_csv_checked,
    safe_commit_many,
)

from .storage_transactions import transactional

from .event_circuits import resolve_event_circuit


AUDIT_COLUMNS = [
    "AuditTimestampUTC",
    "race_event_id",
    "Year",
    "gp_slug",
    "CircuitReferenceSlug",
    "CircuitLayoutSlug",
    "PreviousRecordLap_sec",
    "ActualFastestLap_sec",
    "NewRecordLap_sec",
    "Decision",
    "OfficialSource",
    "SourceSHA256",
    "SourceVerifiedAtUTC",
    "PredictionRowHash",
    "HistoricalInputsChanged",
    "AuditRecordHash",
]


def _positive(value):

    value = float(value)

    if not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid lap time")

    return value


def _timestamp(value):

    timestamp = pd.Timestamp(value)

    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError(
            "Timezone-aware verification required"
        )

    return timestamp.tz_convert("UTC")


def _hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def _one(frame, year, slug):

    mask = (
        pd.to_numeric(
            frame["Year"],
            errors="coerce"
        ).eq(int(year))
        & frame["gp_slug"].astype(str).eq(str(slug))
    )

    if int(mask.sum()) != 1:
        raise ValueError("Event must be unique")

    return frame.loc[mask].iloc[0]


def recordlap_decision(
    current_record,
    actual,
    expected_layout,
    observed_layout,
):

    current_record = _positive(current_record)
    actual = _positive(actual)

    if not expected_layout or not observed_layout:
        raise ValueError("Circuit layout missing")

    if str(expected_layout) != str(observed_layout):
        raise ValueError("Circuit layout mismatch")

    return (
        "UPDATED"
        if Decimal(str(actual)) <
           Decimal(str(current_record))
        else "NO_CHANGE"
    )


@transactional
def update_recordlap_after_race(
    year,
    gp_slug,
    *,
    official_actual_sec,
    official_source,
    source_sha256,
    source_verified_at_utc,
    verified_layout_slug,
):

    year = int(year)
    gp_slug = str(gp_slug).strip()

    event_id = f"{year}_{gp_slug}"

    actual = _positive(official_actual_sec)

    if not str(official_source or "").strip():
        raise ValueError("Official source required")

    if (
        len(str(source_sha256)) != 64
        or any(
            c not in "0123456789abcdef"
            for c in str(source_sha256).lower()
        )
    ):
        raise ValueError("Source SHA256 required")

    verified_at = _timestamp(
        source_verified_at_utc
    )

    now = pd.Timestamp.now(tz="UTC")

    if verified_at > now:
        raise ValueError(
            "Source verification is in the future"
        )

    protected_paths = [
        CONFIG.test_path,
        CONFIG.overview_path,
        CONFIG.training_path,
        CONFIG.prediction_ledger_path,
        CONFIG.model_log_path,
        CONFIG.registry_path,
    ]

    protected_paths = [
        p for p in protected_paths if p.exists()
    ]

    protected_before = {
        str(p): _hash(p)
        for p in protected_paths
    }

    test = read_csv_checked(CONFIG.test_path)

    overview = read_csv_checked(
        CONFIG.overview_path
    )

    circuits = read_csv_checked(
        CONFIG.circuit_info_path
    )

    ledger = read_csv_checked(
        CONFIG.prediction_ledger_path
    )

    row = _one(overview, year, gp_slug)
    test_row = _one(test, year, gp_slug)

    if str(row["RaceStatus"]) != "evaluated":
        raise ValueError("Race must be evaluated")

    if str(test_row["RaceStatus"]) != "evaluated":
        raise ValueError(
            "Test lifecycle is inconsistent"
        )

    if _positive(row["ActualFastestLap_sec"]) != actual:
        raise ValueError(
            "Official actual differs from stored actual"
        )

    prediction = ledger.loc[
        ledger["race_event_id"]
        .astype(str)
        .eq(event_id)
    ]

    if len(prediction) != 1:
        raise ValueError(
            "Immutable prediction must be unique"
        )

    prediction = prediction.iloc[0]

    if str(prediction["ImmutableFlag"]) not in (
        "1", "1.0", "True"
    ):
        raise ValueError(
            "Prediction is not immutable"
        )

    from .prediction import _timing_record_hash

    if (
        str(prediction["PredictionRowHash"])
        != _timing_record_hash(prediction)
    ):
        raise ValueError(
            "Immutable prediction hash invalid"
        )

    if verified_at <= _timestamp(
        prediction["PredictionTimestampUTC"]
    ):
        raise ValueError(
            "Verification predates prediction"
        )

    reference, reference_slug, layout_slug = (
        resolve_event_circuit(
            year,
            gp_slug,
            circuits,
        )
    )

    if not layout_slug:
        raise ValueError(
            "Canonical event layout unavailable"
        )

    layouts = [
        verified_layout_slug,
        row.get("CircuitLayoutSlug"),
        test_row.get("CircuitLayoutSlug"),
        prediction.get("CircuitLayoutSlug"),
        reference.get("CircuitLayoutSlug"),
    ]

    if any(
        str(value) != str(layout_slug)
        for value in layouts
    ):
        raise ValueError(
            "Circuit layout evidence mismatch"
        )

    mask = (
        circuits["gp_slug"]
        .astype(str)
        .eq(reference_slug)
    )

    if int(mask.sum()) != 1:
        raise ValueError(
            "Central circuit reference not unique"
        )

    current_record = _positive(
        circuits.loc[
            mask, "RecordLap_sec"
        ].iloc[0]
    )

    audit_path = (
        CONFIG.audit_dir
        / "post_race_recordlap_audit.csv"
    )

    if audit_path.exists():

        audit = pd.read_csv(
            audit_path,
            dtype=str,
            keep_default_na=False
        )

        if list(audit.columns) != AUDIT_COLUMNS:
            raise ValueError("Audit schema mismatch")

    else:

        audit = pd.DataFrame(
            columns=AUDIT_COLUMNS
        )

    previous = audit.loc[
        audit["race_event_id"].eq(event_id)
    ]

    if len(previous):

        if len(previous) != 1:
            raise ValueError(
                "Duplicate record audit"
            )

        saved = previous.iloc[0]

        payload = {
            c: str(saved[c])
            for c in AUDIT_COLUMNS
            if c != "AuditRecordHash"
        }

        expected_hash = hashlib.sha256(
            json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":")
            ).encode()
        ).hexdigest()

        if expected_hash != saved["AuditRecordHash"]:
            raise ValueError("Audit hash invalid")

        if (
            float(saved["ActualFastestLap_sec"])
            != actual
            or saved["SourceSHA256"]
            != source_sha256
            or saved["OfficialSource"]
            != official_source
            or saved["PredictionRowHash"]
            != str(prediction["PredictionRowHash"])
        ):
            raise ValueError(
                "Existing audit evidence differs"
            )

        return {
            "ok": True,
            "idempotent": True,
            "Decision": saved["Decision"],
            "HistoricalInputsChanged": 0,
        }

    decision = recordlap_decision(
        current_record,
        actual,
        layout_slug,
        verified_layout_slug,
    )

    new_record = (
        actual
        if decision == "UPDATED"
        else current_record
    )

    record = {
        "AuditTimestampUTC": now.isoformat(),
        "race_event_id": event_id,
        "Year": str(year),
        "gp_slug": gp_slug,
        "CircuitReferenceSlug": str(reference_slug),
        "CircuitLayoutSlug": str(layout_slug),
        "PreviousRecordLap_sec": f"{current_record:.3f}",
        "ActualFastestLap_sec": f"{actual:.3f}",
        "NewRecordLap_sec": f"{new_record:.3f}",
        "Decision": decision,
        "OfficialSource": str(official_source),
        "SourceSHA256": str(source_sha256),
        "SourceVerifiedAtUTC": verified_at.isoformat(),
        "PredictionRowHash": str(
            prediction["PredictionRowHash"]
        ),
        "HistoricalInputsChanged": "0",
    }

    record["AuditRecordHash"] = hashlib.sha256(
        json.dumps(
            record,
            sort_keys=True,
            separators=(",", ":")
        ).encode()
    ).hexdigest()

    new_audit = pd.concat(
        [
            audit,
            pd.DataFrame([record])
        ],
        ignore_index=True
    )

    items = {
        audit_path: new_audit
    }

    if decision == "UPDATED":

        new_circuits = circuits.copy(deep=True)

        new_circuits.loc[
            mask, "RecordLap_sec"
        ] = new_record

        items[
            CONFIG.circuit_info_path
        ] = new_circuits

    def audit_validator(frame):

        if len(frame) != len(audit) + 1:
            raise ValueError(
                "Unexpected audit row count"
            )

        if int(
            frame["race_event_id"].eq(event_id).sum()
        ) != 1:
            raise ValueError(
                "Audit event is not unique"
            )

        if (
            str(frame.iloc[-1]["AuditRecordHash"])
            != record["AuditRecordHash"]
        ):
            raise ValueError(
                "Audit hash mismatch"
            )

        return True

    validators = {
        audit_path: audit_validator
    }

    if decision == "UPDATED":

        def circuit_validator(frame):

            pd.testing.assert_frame_equal(
                frame.reset_index(drop=True),
                new_circuits.reset_index(drop=True),
                check_dtype=False,
                check_exact=False,
                atol=1e-9,
                rtol=0
            )

            return True

        validators[
            CONFIG.circuit_info_path
        ] = circuit_validator

    safe_commit_many(
        items,
        validators=validators,
        backup_dir=CONFIG.backup_dir
    )

    protected_after = {
        str(p): _hash(p)
        for p in protected_paths
    }

    if protected_before != protected_after:
        raise RuntimeError(
            "Protected historical files changed"
        )

    final_audit = pd.read_csv(
        audit_path,
        dtype=str,
        keep_default_na=False
    )

    pd.testing.assert_frame_equal(
        audit.reset_index(drop=True),
        final_audit.iloc[:len(audit)]
        .reset_index(drop=True),
        check_exact=True
    )

    final_circuits = read_csv_checked(
        CONFIG.circuit_info_path
    )

    observed_record = float(
        final_circuits.loc[
            final_circuits["gp_slug"]
            .astype(str)
            .eq(reference_slug),
            "RecordLap_sec"
        ].iloc[0]
    )

    if abs(observed_record - new_record) > 0.000001:
        raise RuntimeError(
            "Circuit record readback mismatch"
        )

    return {
        "ok": True,
        "idempotent": False,
        "Decision": decision,
        "PreviousRecordLap_sec": current_record,
        "NewRecordLap_sec": new_record,
        "ActualFastestLap_sec": actual,
        "HistoricalInputsChanged": 0,
    }
