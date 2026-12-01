
"""Append-only transaction-safe source-byte register."""

import base64
import hashlib
import json

from pathlib import Path, PurePosixPath

import pandas as pd

from .config import CONFIG

from .io import safe_commit_many

from .post_race_audit_storage import (
    object_hash,
    load_register,
    text_frame,
)


REGISTER = "post_race_source_evidence_v1.csv"

COLUMNS = [
    "SourceID",
    "race_event_id",
    "RunID",
    "PredictionRowHash",
    "RelativeName",
    "SourceSHA256",
    "ByteCount",
    "ContentBase64",
]


def require(condition, message):

    if not condition:
        raise ValueError(message)


def digest(raw):

    return hashlib.sha256(
        raw
    ).hexdigest()


def safe_name(name):

    path = PurePosixPath(
        str(name)
    )

    require(
        not path.is_absolute()

        and ".." not in path.parts

        and "\\" not in str(name)

        and path.suffix.lower()
        in {".json", ".pdf"},

        "Invalid source evidence name"
    )

    return path.as_posix()


def validate_archive(frame):

    frame = text_frame(frame)

    require(
        list(frame.columns)
        == COLUMNS,

        "Source register schema invalid"
    )

    require(
        frame["SourceID"].is_unique,

        "Duplicate source evidence identity"
    )

    for _, row in frame.iterrows():

        safe_name(
            row["RelativeName"]
        )

        raw = base64.b64decode(
            row["ContentBase64"],

            validate=True,
        )

        require(
            len(raw)
            == int(row["ByteCount"]),

            "Source byte count mismatch"
        )

        require(
            digest(raw)
            == row["SourceSHA256"],

            "Archived source bytes changed"
        )

        identity = {

            field: row[field]

            for field in (
                "race_event_id",
                "RunID",
                "PredictionRowHash",
                "RelativeName",
                "SourceSHA256",
            )
        }

        require(
            object_hash(identity)

            == row["SourceID"],

            "Archived source identity invalid"
        )

    return True


def read_archive():

    frame = load_register(
        CONFIG.audit_dir / REGISTER,

        COLUMNS,
    )

    validate_archive(frame)

    return frame


def store_sources(link, sources):

    if not sources:
        return []

    old = read_archive()

    existing = set(
        old["SourceID"]
    )

    new_rows = []

    refs = []

    for name, raw in sorted(
        sources.items()
    ):

        name = safe_name(name)

        require(
            isinstance(raw, bytes)

            and 0 < len(raw)
            <= 10 * 1024**2,

            "Invalid source bytes or size"
        )

        if name.endswith(".json"):

            json.loads(raw)

        if name.endswith(".pdf"):

            require(
                raw.startswith(b"%PDF-")

                and b"%%EOF" in raw[-4096:],

                "Invalid PDF source bytes"
            )

        identity = {
            "race_event_id":
                link["race_event_id"],

            "RunID":
                link["RunID"],

            "PredictionRowHash":
                link["PredictionRowHash"],

            "RelativeName":
                name,

            "SourceSHA256":
                digest(raw),
        }

        source_id = object_hash(
            identity
        )

        refs.append({
            **identity,

            "SourceID":
                source_id,
        })

        if source_id in existing:
            continue

        existing.add(source_id)

        new_rows.append({
            "SourceID": source_id,

            **identity,

            "ByteCount":
                str(len(raw)),

            "ContentBase64":
                base64.b64encode(
                    raw
                ).decode("ascii"),
        })

    if new_rows:

        candidate = text_frame(
            pd.concat(
                [
                    old,

                    pd.DataFrame(
                        new_rows,

                        columns=COLUMNS,
                    )
                ],

                ignore_index=True,
            )
        )

        validate_archive(candidate)

        def validator(observed):

            pd.testing.assert_frame_equal(
                text_frame(observed)
                .reset_index(drop=True),

                candidate
                .reset_index(drop=True),

                check_dtype=False,

                check_exact=True,
            )

            return validate_archive(
                observed
            )

        safe_commit_many(
            {
                CONFIG.audit_dir / REGISTER:
                    candidate,
            },

            validators={
                CONFIG.audit_dir / REGISTER:
                    validator,
            },

            backup_dir=CONFIG.backup_dir,
        )

        observed = read_archive()

        pd.testing.assert_frame_equal(
            observed.iloc[:len(old)]
            .reset_index(drop=True),

            old.reset_index(drop=True),

            check_exact=True,
        )

    verify_source_refs(
        refs, link
    )

    return refs


def verify_source_refs(refs, link):

    if not refs:
        return False

    frame = read_archive()

    for ref in refs:

        target = frame.loc[
            frame["SourceID"].eq(
                ref["SourceID"]
            )
        ]

        require(
            len(target) == 1,

            "Referenced source evidence missing"
        )

        row = target.iloc[0]

        for field in (
            "race_event_id",
            "RunID",
            "PredictionRowHash",
        ):

            require(
                row[field] == link[field],

                "Archived source event mismatch"
            )

        for field in (
            "RelativeName",
            "SourceSHA256",
        ):

            require(
                row[field] == ref[field],

                "Archived source reference mismatch"
            )

    return True


def collect_json_files(folder):

    folder = Path(folder)

    result = {}

    for path in sorted(
        folder.rglob("*.json")
    ):

        require(
            not path.is_symlink(),

            "Source symlink forbidden"
        )

        result[
            path.relative_to(
                folder
            ).as_posix()
        ] = path.read_bytes()

    return result
