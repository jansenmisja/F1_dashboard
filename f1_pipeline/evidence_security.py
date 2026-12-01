
"""Fail-closed post-race evidence policy.

G01-G12 remain unchanged.

Approval booleans supplied by a caller are not
independent evidence of authorization.

Automatic feature promotions and retraining are forbidden.
"""

import math
import hashlib

from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from .config import CONFIG


POLICY_VERSION = "post_race_evidence_security_v1"


class EvidenceRequired(ValueError):

    pass


def require(condition, message):

    if not condition:
        raise ValueError(message)


def validate_alert_transitions(transitions):

    if not transitions:
        return

    registry = pd.read_csv(
        CONFIG.audit_dir
        / "audit_feature_registry.csv"
    )

    require(
        registry["FeatureName"].is_unique,
        "Feature registry identity ambiguous"
    )

    registered = set(
        registry["FeatureName"].astype(str)
    )

    for transition in transitions:

        require(
            transition.get("Approved") is True,
            "Unapproved transition"
        )

        require(
            str(transition.get("FeatureName"))
            in registered,

            "Unregistered feature transition"
        )

        # A caller cannot independently authorize
        # its own status transition.
        #
        # Until a separately trusted approval
        # register is implemented, fail closed.

        raise EvidenceRequired(
            "Independent feature transition "
            "approval evidence required"
        )


def validate_weather_consistency(result):

    require(
        result.get("AuditOnly") == 1,
        "Weather evidence must be audit-only"
    )

    require(
        result.get("OperationalUseAllowed") == 0,
        "Operational weather use forbidden"
    )

    if result.get("ClassificationApproved") is not True:
        return result

    race = result.get(
        "RaceConditionRealized"
    )

    lap = result.get(
        "FastestLapCondition"
    )

    require(
        race in {"dry", "wet", "mixed"},
        "Unsupported race classification"
    )

    require(
        lap in {"dry", "wet"},
        "Unsupported fastest-lap classification"
    )

    race_flag = result.get(
        "WetConditionRealizedFlag"
    )

    lap_flag = result.get(
        "FastestLapWetFlag"
    )

    pace_flag = result.get(
        "RainPaceRelevantFlag"
    )

    require(
        race_flag in {0, 1}

        and lap_flag in {0, 1}

        and pace_flag in {0, 1},

        "Missing weather classification flags"
    )

    require(
        race_flag == int(
            race in {"wet", "mixed"}
        ),

        "Race condition flag mismatch"
    )

    require(
        lap_flag == int(lap == "wet"),

        "Fastest-lap condition flag mismatch"
    )

    require(
        not (
            race == "dry"
            and lap == "wet"
        ),

        "Contradictory weather classification"
    )

    require(
        not (
            lap == "wet"
            and pace_flag == 0
        ),

        "Wet fastest lap cannot be classified "
        "as rain irrelevant without further review"
    )

    if race == "dry":

        require(
            race_flag == 0
            and lap_flag == 0
            and pace_flag == 0,

            "Dry weather classification inconsistent"
        )

        require(
            float(
                result["R_rain_sum_actual_api"]
            ) == 0.0,

            "Meteorological rain conflicts "
            "with approved dry classification"
        )

    return result


def validate_record_source(evidence):

    require(
        isinstance(evidence, dict),
        "Record evidence must be structured"
    )

    url = urlparse(
        str(evidence.get("SourceURL", ""))
    )

    require(
        url.scheme == "https"

        and url.hostname in {
            "www.fia.com",
            "fia.com",
        }

        and url.username is None
        and url.password is None

        and url.port in {None, 443},

        "Unofficial record source rejected"
    )

    path = Path(
        evidence["SourceFile"]
    ).resolve()

    require(
        path.is_file(),
        "Record source unavailable"
    )

    raw = path.read_bytes()

    require(
        path.suffix.lower() == ".pdf"

        and raw.startswith(b"%PDF-")

        and b"%%EOF" in raw[-4096:],

        "Official PDF document required"
    )

    require(
        len(raw) <= 5 * 1024**2,
        "Official evidence exceeds size limit"
    )

    require(
        hashlib.sha256(raw).hexdigest()
        == evidence["SourceSHA256"],

        "Official source hash mismatch"
    )

    # Domain and file-format checks do NOT prove
    # authenticity or the correctness of a lap.
    #
    # No record mutation is authorized by these
    # checks alone.

    raise EvidenceRequired(
        "Independent official document content "
        "and provenance approval required"
    )
