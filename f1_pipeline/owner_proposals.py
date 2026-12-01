
"""Canonical owner approval proposals.

UI code does not perform business-data mutations.
"""

import hashlib
import io
import re

import pandas as pd

from pypdf import PdfReader

from .config import CONFIG

from .io import read_csv_checked

from .storage_transactions import transactional

from .event_circuits import (
    resolve_event_circuit,
)

from . import post_race_workflow as workflow

from . import evidence_authorization as auth

from .owner_decisions import (
    require_principal,
    proposal_payload,
    record_decision,
)

from .post_race_audit_storage import (
    object_hash,
)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def record_proposal(
    year,
    slug,
    source_url,
):

    require_principal()

    _, row, link, timing = (
        workflow.read_event_context(
            year,
            slug,
        )
    )

    require(
        str(row["RaceStatus"]) == "evaluated",

        "Evaluate the race before record approval"
    )

    require(
        timing["TimingEvidenceClass"]
        == "actual_start_timing_pass",

        "Verified timing evidence required"
    )

    circuit = read_csv_checked(
        CONFIG.circuit_info_path
    )

    reference, reference_slug, layout = (
        resolve_event_circuit(
            year,
            slug,
            circuit,
        )
    )

    actual = float(
        row["ActualFastestLap_sec"]
    )

    previous = float(
        reference["RecordLap_sec"]
    )

    require(
        actual < previous,

        "No circuit record improvement"
    )

    require(
        str(layout)
        == str(row["CircuitLayoutSlug"]),

        "Circuit layout mismatch"
    )

    raw = auth.fetch_official_pdf(
        source_url
    )

    reader = PdfReader(
        io.BytesIO(raw),
        strict=True,
    )

    require(
        not reader.is_encrypted

        and 0 < len(reader.pages) <= 100,

        "Unsupported official document"
    )

    document = " ".join(
        " ".join(
            page.extract_text() or ""

            for page in reader.pages
        ).split()
    )

    event_label = str(slug).replace(
        "_",
        " ",
    )

    require(
        event_label.casefold()
        in document.casefold(),

        "Event label not found in official source"
    )

    require(
        str(year) in document

        and "race fastest laps"
        in document.casefold(),

        "Official race fastest-laps document required"
    )

    tokens = re.findall(
        r"(?<![\d:])\d{1,2}:\d{2}\.\d{3}(?!\d)",

        document,
    )

    require(
        bool(tokens)

        and tokens[0] in auth.official_lap_tokens(
            actual
        ),

        "Official fastest lap not confirmed"
    )

    return proposal_payload(

        "CIRCUIT_RECORD_UPDATE",

        link,

        {
            "SourceURL":
                source_url,

            "SourceSHA256":
                hashlib.sha256(raw).hexdigest(),

            "OfficialActual_sec":
                actual,

            "VerifiedLayoutSlug":
                str(layout),

            "DocumentEventLabel":
                event_label,

            "DocumentQuote":
                tokens[0],

            "PreviousRecordLap_sec":
                previous,

            "NewRecordLap_sec":
                actual,

            "ReferenceSlug":
                str(reference_slug),
        },
    )


def feature_proposal(
    year,
    slug,
    feature_name,
):

    require_principal()

    overview, row, link, timing = (
        workflow.read_event_context(
            year,
            slug,
        )
    )

    require(
        str(row["RaceStatus"]) == "evaluated",

        "Evaluated race required"
    )

    require(
        timing["TimingEvidenceClass"]
        == "actual_start_timing_pass",

        "Verified timing required"
    )

    state = auth.registry_state_record(
        feature_name
    )

    audit = workflow.registry_monitoring(
        overview,
        row,
        year,
        slug,
    )

    require(
        feature_name
        in audit["ValidatedFeatures"],

        "Feature monitoring not validated"
    )

    require(
        state["ForwardEvidenceStatus"]
        != "manual_review_required",

        "Feature review already required"
    )

    return proposal_payload(

        "FEATURE_REVIEW_ALERT",

        link,

        {
            "FeatureName":
                feature_name,

            "PreviousStatus":
                state["ForwardEvidenceStatus"],

            "NewStatus":
                "manual_review_required",

            "RegistryStateSHA256":
                object_hash(state),

            "EvidenceSHA256":
                object_hash(audit),
        },
    )


@transactional
def submit_proposal(
    year,
    slug,
    proposal,
    decision,
):

    require_principal()

    _, row, link, timing = (
        workflow.read_event_context(
            year,
            slug,
        )
    )

    for field in (
        "race_event_id",
        "RunID",
        "PredictionRowHash",
    ):

        require(
            proposal[field] == link[field],

            "Proposal event mismatch"
        )

    purpose = proposal["Purpose"]

    # A previously executed identical YES must
    # not require a second record improvement.

    if (
        purpose == "CIRCUIT_RECORD_UPDATE"
        and str(decision).upper() == "YES"
    ):

        from .owner_decisions import (
            read_decisions,
            verify_recorded_decision,
        )

        from .source_evidence_archive import (
            verify_source_refs,
        )

        history = read_decisions()

        proposal_id = object_hash(proposal)

        matches = history.loc[
            history["ProposalID"].eq(
                proposal_id
            )
        ]

        if not matches.empty:

            last = matches.iloc[-1]

            if last["Decision"] == "YES":

                approval_reference = {
                    "DecisionID":
                        last["DecisionID"],
                    "ProposalID":
                        proposal_id,
                }

                verify_recorded_decision(
                    approval_reference,
                    purpose,
                    link,
                )

                revision = (
                    workflow.latest_workflow_revision(
                        year,
                        slug,
                        run_id=link["RunID"],
                    )
                )

                if revision is not None:

                    control = revision["Bundle"][
                        "RecordLapControl"
                    ]

                    if (
                        control.get("Decision")
                        == "UPDATED"

                        and control.get(
                            "VerifiedApproval"
                        )
                        == approval_reference
                    ):

                        require(
                            verify_source_refs(
                                control[
                                    "SourceArchiveReferences"
                                ],
                                link,
                            ),
                            "Stored record evidence invalid"
                        )

                        circuit = read_csv_checked(
                            CONFIG.circuit_info_path
                        )

                        reference, reference_slug, layout = (
                            resolve_event_circuit(
                                year,
                                slug,
                                circuit,
                            )
                        )

                        require(
                            float(
                                reference["RecordLap_sec"]
                            )
                            == float(
                                proposal["NewRecordLap_sec"]
                            )

                            and str(layout)
                            == proposal[
                                "VerifiedLayoutSlug"
                            ]

                            and str(reference_slug)
                            == proposal["ReferenceSlug"],

                            "Central record changed after approval"
                        )

                        result = (
                            workflow.evaluate_post_race(
                                year,
                                slug,
                                float(
                                    row[
                                        "ActualFastestLap_sec"
                                    ]
                                ),
                            )
                        )

                        require(
                            result["Revision"]["Idempotent"],
                            "Record retry unexpectedly changed revision"
                        )

                        return {
                            "Decision": "YES",
                            "Applied": True,
                            "Approval": {
                                **approval_reference,
                                "Idempotent": True,
                            },
                            "Workflow": result,
                        }

    if purpose == "CIRCUIT_RECORD_UPDATE":

        current = record_proposal(
            year,
            slug,
            proposal["SourceURL"],
        )

    elif purpose == "FEATURE_REVIEW_ALERT":

        current = feature_proposal(
            year,
            slug,
            proposal["FeatureName"],
        )

    else:

        raise ValueError(
            "Unsupported proposal"
        )

    require(
        current == proposal,

        "Proposal evidence changed; review again"
    )

    approval = record_decision(
        proposal,

        decision,
    )

    if str(decision).upper() == "NO":

        return {
            "Decision": "NO",

            "Applied": False,

            "Approval": approval,
        }

    # Stable audit identity must not contain
    # transient execution metadata such as
    # Idempotent or retry results.
    approval_reference = {
        "DecisionID": approval["DecisionID"],
        "ProposalID": approval["ProposalID"],
    }

    kwargs = {}

    if purpose == "CIRCUIT_RECORD_UPDATE":

        kwargs["official_record_evidence"] = {
            **proposal,

            "Approval": approval_reference,
        }

    else:

        kwargs["approved_alert_transitions"] = [
            {
                **proposal,

                "Approved": True,

                "Approval": approval_reference,
            }
        ]

    result = workflow.evaluate_post_race(
        year,

        slug,

        float(
            row["ActualFastestLap_sec"]
        ),

        **kwargs,
    )

    return {
        "Decision": "YES",

        "Applied": True,

        "Approval": approval,

        "Workflow": result,
    }
