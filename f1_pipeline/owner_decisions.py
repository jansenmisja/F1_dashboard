
"""Owner decisions for independently validated proposals.

The UI supplies identity obtained from the authenticated
server session. Arbitrary browser identity input is forbidden.

This module does not authenticate OIDC credentials itself.
The trusted application boundary is responsible for that.
"""

from datetime import datetime, timezone

import contextvars
import json

import pandas as pd

from .config import CONFIG

from .io import safe_commit_many

from .storage_transactions import transactional

from .post_race_audit_storage import (
    canonical_json,
    object_hash,
    load_register,
    text_frame,
)


POLICY = "owner_decision_v1"

REGISTER = "post_race_owner_decisions_v1.csv"

COLUMNS = [
    "DecisionID",
    "ProposalID",
    "Purpose",
    "race_event_id",
    "RunID",
    "PredictionRowHash",
    "ReviewerSubject",
    "ReviewerEmail",
    "Decision",
    "DecisionAtUTC",
    "PayloadJSON",
    "DecisionRowHash",
]

# The authenticated principal is request-context local,
# not a mutable process-wide reviewer identity.

_PRINCIPAL = contextvars.ContextVar(
    "f1_owner_principal",
    default=None,
)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def authorized_identity(
    claims,
    allowed_emails,
):

    require(
        isinstance(claims, dict),

        "Authenticated identity required"
    )

    require(
        claims.get("is_logged_in") is True,

        "User not authenticated"
    )

    require(
        claims.get("email_verified") is True,

        "Verified email required"
    )

    email = str(
        claims.get("email", "")
    ).strip().casefold()

    subject = str(
        claims.get("sub", "")
    ).strip()

    issuer = str(
        claims.get("iss", "")
    ).strip()

    require(
        issuer in {
            "https://accounts.google.com",
            "accounts.google.com",
        },

        "Untrusted identity provider"
    )

    require(
        bool(subject),

        "Authenticated subject missing"
    )

    permitted = {
        str(value).strip().casefold()

        for value in allowed_emails

        if str(value).strip()
    }

    require(
        email in permitted,

        "User not authorized"
    )

    expiry = float(
        claims.get("exp", 0)
    )

    now = datetime.now(
        timezone.utc
    ).timestamp()

    require(
        expiry > now,

        "Authentication expired"
    )

    return {
        "subject": subject,

        "email": email,

        "issuer": issuer,
    }


def bind_authenticated_session(
    claims,
    allowed_emails,
):

    principal = authorized_identity(
        claims,
        allowed_emails,
    )

    return _PRINCIPAL.set(
        principal
    )


def reset_authenticated_session(token):

    _PRINCIPAL.reset(token)


def require_principal():

    principal = _PRINCIPAL.get()

    require(
        principal is not None,

        "Authenticated owner session required"
    )

    return dict(principal)


def proposal_payload(
    purpose,
    link,
    fields,
):

    require(
        purpose in {
            "FEATURE_REVIEW_ALERT",
            "CIRCUIT_RECORD_UPDATE",
        },

        "Unknown proposal purpose"
    )

    fixed = {
        "PolicyVersion": POLICY,

        "Purpose": purpose,

        "race_event_id":
            link["race_event_id"],

        "RunID":
            link["RunID"],

        "PredictionRowHash":
            link["PredictionRowHash"],
    }

    require(
        not set(fixed).intersection(fields),

        "Proposal identity fields cannot be overridden"
    )

    return {
        **fixed,

        **fields,
    }


def validate_decisions(frame):

    frame = text_frame(frame)

    require(
        list(frame.columns) == COLUMNS,

        "Owner decision schema invalid"
    )

    require(
        frame["DecisionID"].is_unique,

        "Duplicate decision identity"
    )

    for _, row in frame.iterrows():

        payload = json.loads(
            row["PayloadJSON"]
        )

        require(
            object_hash(payload)
            == row["ProposalID"],

            "Proposal hash mismatch"
        )

        require(
            row["Decision"] in {
                "YES", "NO"
            },

            "Invalid owner decision"
        )

        for field in (
            "Purpose",
            "race_event_id",
            "RunID",
            "PredictionRowHash",
        ):

            require(
                payload[field] == row[field],

                "Decision identity mismatch"
            )

        require(
            object_hash({

                key: value

                for key, value in row.to_dict().items()

                if key != "DecisionRowHash"
            }) == row["DecisionRowHash"],

            "Decision row hash mismatch"
        )

    return True


def read_decisions():

    frame = load_register(
        CONFIG.audit_dir / REGISTER,

        COLUMNS,
    )

    validate_decisions(frame)

    return frame


@transactional
def record_decision(
    payload,
    decision,
):

    principal = require_principal()

    decision = str(decision).upper()

    require(
        decision in {"YES", "NO"},

        "Explicit YES or NO required"
    )

    require(
        payload["PolicyVersion"] == POLICY,

        "Decision policy mismatch"
    )

    proposal_id = object_hash(
        payload
    )

    old = read_decisions()

    previous = old.loc[
        old["ProposalID"].eq(
            proposal_id
        )
    ]

    if not previous.empty:

        last = previous.iloc[-1]

        if last["Decision"] == decision:

            return {
                "DecisionID": last["DecisionID"],

                "ProposalID": proposal_id,

                "Idempotent": True,
            }

    now = datetime.now(
        timezone.utc
    ).isoformat()

    record = {
        "ProposalID": proposal_id,

        "Purpose": payload["Purpose"],

        "race_event_id":
            payload["race_event_id"],

        "RunID":
            payload["RunID"],

        "PredictionRowHash":
            payload["PredictionRowHash"],

        "ReviewerSubject":
            principal["subject"],

        "ReviewerEmail":
            principal["email"],

        "Decision": decision,

        "DecisionAtUTC": now,

        "PayloadJSON":
            canonical_json(payload),
    }

    record["DecisionID"] = object_hash(
        record
    )

    record["DecisionRowHash"] = object_hash(
        record
    )

    candidate = text_frame(
        pd.concat(
            [
                old,

                pd.DataFrame(
                    [record],

                    columns=COLUMNS,
                ),
            ],

            ignore_index=True,
        )
    )

    def validator(observed):

        validate_decisions(
            observed
        )

        pd.testing.assert_frame_equal(
            text_frame(observed)
            .reset_index(drop=True),

            candidate
            .reset_index(drop=True),

            check_dtype=False,

            check_exact=True,
        )

        return True

    path = CONFIG.audit_dir / REGISTER

    safe_commit_many(
        {
            path: candidate,
        },

        validators={
            path: validator,
        },

        backup_dir=CONFIG.backup_dir,
    )

    return {
        "DecisionID":
            record["DecisionID"],

        "ProposalID":
            proposal_id,

        "Idempotent": False,
    }


def verify_recorded_decision(
    approval,
    purpose,
    link,
):

    require_principal()

    require(
        isinstance(approval, dict)

        and "DecisionID" in approval

        and "ProposalID" in approval,

        "Recorded owner decision required"
    )

    frame = read_decisions()

    selected = frame.loc[
        frame["ProposalID"].eq(
            approval["ProposalID"]
        )
    ]

    require(
        not selected.empty,

        "Owner decision not found"
    )

    row = selected.iloc[-1]

    require(
        row["DecisionID"]
        == approval["DecisionID"],

        "Decision superseded"
    )

    require(
        row["Decision"] == "YES",

        "Proposal not approved"
    )

    require(
        row["Purpose"] == purpose,

        "Approval purpose mismatch"
    )

    for field in (
        "race_event_id",
        "RunID",
        "PredictionRowHash",
    ):

        require(
            row[field] == link[field],

            "Owner decision event mismatch"
        )

    payload = json.loads(
        row["PayloadJSON"]
    )

    # These compatibility fields are audit metadata,
    # derived from the recorded owner decision.

    payload["ApprovedAtUTC"] = (
        row["DecisionAtUTC"]
    )

    payload["Reason"] = (
        "Explicit authenticated owner approval"
    )

    return payload
