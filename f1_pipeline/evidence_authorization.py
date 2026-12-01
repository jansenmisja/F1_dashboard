
"""Independent evidence authorization.

The application contains no private signing key.

A deployment-controlled public verification key is
required for positive alert and record authorization.
"""

import base64
import hashlib
import io
import math
import os
import re
import tempfile

from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

from pypdf import PdfReader

from .config import CONFIG

from .post_race_audit_storage import (
    canonical_json,
    object_hash,
)

from .evidence_security import EvidenceRequired



APPROVAL_POLICY = "owner_decision_v1"


def require(condition, message):

    if not condition:
        raise ValueError(message)


def verify_approval(
    approval,
    purpose,
    link,
):

    from .owner_decisions import (
        verify_recorded_decision,
    )

    return verify_recorded_decision(
        approval,

        purpose,

        link,
    )


def registry_state_record(feature_name):

    registry = pd.read_csv(
        CONFIG.audit_dir
        / "audit_feature_registry.csv",

        dtype=str,

        keep_default_na=False,
    )

    states = pd.read_csv(
        CONFIG.audit_dir
        / "audit_feature_registry_state.csv",

        dtype=str,

        keep_default_na=False,
    )

    require(
        registry["FeatureName"].is_unique

        and states["FeatureName"].is_unique,

        "Feature registry identity ambiguous"
    )

    require(
        feature_name in set(
            registry["FeatureName"]
        ),

        "Unregistered feature transition"
    )

    target = states.loc[
        states["FeatureName"].eq(
            feature_name
        )
    ]

    require(
        len(target) == 1,

        "Feature state identity ambiguous"
    )

    return target.iloc[0].to_dict()


def verify_alert_transitions(
    transitions,
    link,
    feature_audit,
):

    verified = []

    for transition in transitions:

        require(
            transition.get("Approved")
            is True,

            "Unapproved transition"
        )

        name = str(
            transition.get(
                "FeatureName", ""
            )
        )

        state = registry_state_record(
            name
        )

        approval = transition.get(
            "Approval"
        )

        payload = verify_approval(
            approval,

            "FEATURE_REVIEW_ALERT",

            link,
        )

        for field in (
            "FeatureName",
            "PreviousStatus",
            "NewStatus",
        ):

            require(
                payload.get(field)

                == transition.get(field),

                "Signed transition content mismatch"
            )

        require(
            transition["PreviousStatus"]

            == state["ForwardEvidenceStatus"],

            "Transition does not match canonical state"
        )

        require(
            transition["NewStatus"]

            == "manual_review_required",

            "Only manual-review alerts are authorized"
        )

        require(
            transition["PreviousStatus"]

            != transition["NewStatus"],

            "Not a status transition"
        )

        require(
            payload.get(
                "RegistryStateSHA256"
            )

            == object_hash(state),

            "Signed registry snapshot mismatch"
        )

        require(
            payload.get(
                "EvidenceSHA256"
            )

            == object_hash(feature_audit),

            "Signed monitoring evidence mismatch"
        )

        require(
            name in feature_audit[
                "ValidatedFeatures"
            ],

            "Feature formula not validated"
        )

        verified.append(
            approval
        )

    return verified


def approved_fia_url(value):

    url = urlparse(
        str(value)
    )

    require(
        url.scheme == "https"

        and url.hostname in {
            "fia.com",
            "www.fia.com",
        }

        and url.username is None

        and url.password is None

        and url.port in {None, 443}

        and url.path.lower().endswith(".pdf"),

        "Official FIA PDF URL required"
    )

    return str(value)


def fetch_official_pdf(url):

    url = approved_fia_url(
        url
    )

    with requests.get(
        url,

        timeout=(10, 90),

        allow_redirects=False,

        stream=True,
    ) as response:

        require(
            response.status_code == 200,

            f"Official document HTTP "
            f"{response.status_code}"
        )

        chunks = []

        length = 0

        for chunk in response.iter_content(
            chunk_size=65536
        ):

            length += len(chunk)

            require(
                length <= 5 * 1024**2,

                "Official document too large"
            )

            chunks.append(chunk)

        return b"".join(chunks)


def normalized_text(value):

    return " ".join(
        str(value).split()
    ).casefold()


def official_lap_tokens(seconds):

    seconds = float(seconds)

    minutes = int(seconds // 60)

    remaining = seconds - minutes * 60

    return {
        f"{seconds:.3f}",

        f"{minutes}:{remaining:06.3f}",
    }


def verify_official_document(
    evidence,
    row,
    link,
):

    require(
        isinstance(evidence, dict),

        "Structured official evidence required"
    )

    payload = verify_approval(
        evidence.get("Approval"),

        "CIRCUIT_RECORD_UPDATE",

        link,
    )

    required = (
        "SourceURL",

        "SourceSHA256",

        "OfficialActual_sec",

        "VerifiedLayoutSlug",

        "DocumentEventLabel",

        "DocumentQuote",
    )

    for field in required:

        require(
            payload.get(field)
            == evidence.get(field),

            "Signed document evidence differs"
        )

    require(
        payload["VerifiedLayoutSlug"]

        == str(
            row["CircuitLayoutSlug"]
        ),

        "Verified layout mismatch"
    )

    actual = float(
        row["ActualFastestLap_sec"]
    )

    require(
        math.isfinite(actual)

        and actual > 0

        and abs(
            actual

            - float(
                payload["OfficialActual_sec"]
            )
        ) < 0.000001,

        "Official fastest lap mismatch"
    )

    url = approved_fia_url(
        payload["SourceURL"]
    )

    raw = fetch_official_pdf(
        url
    )

    require(
        raw.startswith(b"%PDF-")

        and b"%%EOF" in raw[-4096:],

        "Official PDF format invalid"
    )

    require(
        hashlib.sha256(raw).hexdigest()

        == payload["SourceSHA256"],

        "Downloaded official document hash differs"
    )

    reader = PdfReader(
        io.BytesIO(raw),
        strict=True,
    )

    require(
        not reader.is_encrypted,

        "Encrypted record evidence unsupported"
    )

    require(
        0 < len(reader.pages) <= 100,

        "Official document page limit exceeded"
    )

    document_text = normalized_text(
        " ".join(

            page.extract_text() or ""

            for page in reader.pages
        )
    )

    quote = normalized_text(
        payload["DocumentQuote"]
    )

    event_label = normalized_text(
        payload["DocumentEventLabel"]
    )

    require(
        len(event_label) >= 3

        and event_label in document_text,

        "Reviewed event label absent from PDF"
    )

    require(
        str(int(row["Year"]))

        in document_text,

        "Race year absent from PDF"
    )

    require(
        bool(quote)

        and quote in document_text,

        "Reviewed document excerpt not found"
    )

    require(
        any(

            re.search(
                r"(?<![\d.])"
                + re.escape(token)
                + r"(?![\d.])",

                quote,
            )

            for token in official_lap_tokens(
                actual
            )
        ),

        "Official lap not present in approved excerpt"
    )

    return raw, payload
