
"""Approved W01-W09 audit-only weather classification.

This module does not mutate weather forecasts, predictions,
historical features, model parameters or reliability scores.
"""

from pathlib import Path
import hashlib
import json

import pandas as pd
import numpy as np


POLICY_VERSION = "weather_track_evidence_v1"

NOMINAL_GAP_SEC = 120
TIMESTAMP_TOLERANCE_SEC = 1

APPROVED_EVENT = "2026_qatar"

APPROVED_RUN_ID = (
    "2026_qatar_20261129T093713241535Z"
)

APPROVED_PREDICTION_HASH = (
    "ca9b1854aa39ca246687de8c5f120b9591"
    "b50a10df5c7d66a5f7cca5acc9818c"
)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def digest(raw):

    return hashlib.sha256(raw).hexdigest()


def verified_source(folder, manifest, name):

    source = manifest["Sources"][name]

    folder = Path(folder).resolve()

    path = (
        folder / source["RawFile"]
    ).resolve()

    require(
        path.parent == folder,
        "Invalid evidence file path"
    )

    raw = path.read_bytes()

    require(
        digest(raw) == source["SourceSHA256"],
        f"Evidence hash mismatch: {name}"
    )

    records = json.loads(raw)

    require(
        isinstance(records, list),
        f"Invalid source payload: {name}"
    )

    require(
        len(records) == source["RecordCount"],
        f"Source row count mismatch: {name}"
    )

    return pd.DataFrame(records)


def classify_dry_conditions(
    weather,
    start,
    end,
    lap_start,
    lap_end,
    compound,
):

    start = pd.Timestamp(start)
    end = pd.Timestamp(end)

    lap_start = pd.Timestamp(lap_start)
    lap_end = pd.Timestamp(lap_end)

    require(
        all(
            t.tzinfo is not None
            for t in (start, end, lap_start, lap_end)
        ),
        "Timezone-aware timestamps required"
    )

    require(
        start <= lap_start < lap_end <= end,
        "Fastest lap outside verified race window"
    )

    w = weather.copy()

    w["TimestampUTC"] = pd.to_datetime(
        w["date"],
        utc=True,
        format="ISO8601",
        errors="raise"
    )

    require(
        not w["TimestampUTC"].duplicated().any(),
        "Duplicate weather timestamps"
    )

    w["rainfall"] = pd.to_numeric(
        w["rainfall"],
        errors="coerce"
    )

    w = w.sort_values("TimestampUTC")

    race = w.loc[
        w["TimestampUTC"].between(start, end)
    ].copy()

    require(
        len(race) >= 2,
        "Insufficient race weather samples"
    )

    require(
        race["rainfall"].isin([0, 1]).all(),
        "Missing or invalid rainfall evidence"
    )

    limit = (
        NOMINAL_GAP_SEC
        + TIMESTAMP_TOLERANCE_SEC
    )

    max_gap = float(
        race["TimestampUTC"]
        .diff()
        .dropna()
        .dt.total_seconds()
        .max()
    )

    start_gap = (
        race["TimestampUTC"].min() - start
    ).total_seconds()

    end_gap = (
        end - race["TimestampUTC"].max()
    ).total_seconds()

    race_coverage = (
        max_gap <= limit
        and start_gap <= limit
        and end_gap <= limit
    )

    previous = race.loc[
        race["TimestampUTC"].le(lap_start)
    ].tail(1)

    following = race.loc[
        race["TimestampUTC"].ge(lap_end)
    ].head(1)

    inside = race.loc[
        race["TimestampUTC"].between(
            lap_start,
            lap_end
        )
    ]

    lap_coverage = False
    lap_rain_samples = None

    if not previous.empty and not following.empty:

        surrounding = pd.concat(
            [previous, inside, following]
        ).drop_duplicates(
            subset=["TimestampUTC"]
        ).sort_values("TimestampUTC")

        gaps = (
            surrounding["TimestampUTC"]
            .diff()
            .dropna()
            .dt.total_seconds()
        )

        pre_gap = (
            lap_start
            - previous["TimestampUTC"].iloc[0]
        ).total_seconds()

        post_gap = (
            following["TimestampUTC"].iloc[0]
            - lap_end
        ).total_seconds()

        lap_coverage = (
            pre_gap <= limit
            and post_gap <= limit
            and not gaps.empty
            and gaps.max() <= limit
        )

        lap_rain_samples = int(
            surrounding["rainfall"].eq(1).sum()
        )

    rain_samples = int(
        race["rainfall"].eq(1).sum()
    )

    slick = str(compound).upper() in {
        "SOFT", "MEDIUM", "HARD"
    }

    supported = (
        race_coverage
        and lap_coverage
        and rain_samples == 0
        and lap_rain_samples == 0
        and slick
    )

    return {
        "CoveragePassed": bool(race_coverage),
        "FastestLapCoveragePassed": bool(lap_coverage),
        "WeatherSamples": int(len(race)),
        "RainfallPositiveSamples": rain_samples,
        "FastestLapRainfallPositiveSamples":
            lap_rain_samples,
        "MaximumGap_sec": round(max_gap, 3),
        "StartGap_sec": round(start_gap, 3),
        "EndGap_sec": round(end_gap, 3),
        "DryConditionsSupported": bool(supported),
    }


def finalize_qatar_weather(
    weather_audit,
    track_dir,
):

    track_dir = Path(track_dir)

    track = json.loads(
        (
            track_dir / "track_condition_evidence.json"
        ).read_text()
    )

    finish = json.loads(
        (
            track_dir / "race_finish_evidence.json"
        ).read_text()
    )

    for manifest in (weather_audit, track, finish):

        require(
            manifest["race_event_id"] == APPROVED_EVENT,
            "Event not covered by approved classification"
        )

        require(
            manifest["RunID"] == APPROVED_RUN_ID,
            "Approved RunID mismatch"
        )

        require(
            manifest["PredictionRowHash"]
            == APPROVED_PREDICTION_HASH,
            "Approved prediction hash mismatch"
        )

    require(
        weather_audit["MeteorologicalVerification"]
        == "SOURCE_RECONSTRUCTION_VALIDATED",
        "Meteorological evidence not validated"
    )

    require(
        weather_audit["R_rain_sum_actual_api"] == 0.0,
        "Historical reconstruction is not dry"
    )

    sessions = verified_source(
        track_dir, track, "sessions"
    )

    weather = verified_source(
        track_dir, track, "weather"
    )

    laps = verified_source(
        track_dir, track, "laps"
    )

    stints = verified_source(
        track_dir, track, "stints"
    )

    control = verified_source(
        track_dir, finish, "race_control"
    )

    classification = verified_source(
        track_dir, finish, "session_result"
    )

    session_key = int(track["SessionKey"])

    require(
        int(finish["SessionKey"]) == session_key,
        "Finish session mismatch"
    )

    require(
        len(sessions) == 1
        and int(sessions.iloc[0]["year"]) == 2026
        and sessions.iloc[0]["country_name"] == "Qatar"
        and sessions.iloc[0]["session_name"] == "Race",
        "Unexpected race session"
    )

    for frame in (
        sessions, weather, laps,
        stints, control, classification
    ):

        require(
            pd.to_numeric(
                frame["session_key"],
                errors="coerce"
            ).eq(session_key).all(),
            "Raw source session mismatch"
        )

    # Recompute fastest lap and tyre compound.

    laps["lap_duration"] = pd.to_numeric(
        laps["lap_duration"], errors="coerce"
    )

    laps["lap_number"] = pd.to_numeric(
        laps["lap_number"], errors="coerce"
    )

    laps["LapStartUTC"] = pd.to_datetime(
        laps["date_start"],
        utc=True,
        format="ISO8601",
        errors="coerce"
    )

    valid = laps.loc[
        np.isfinite(laps["lap_duration"])
        & laps["lap_duration"].gt(0)
    ].copy()

    require(
        not valid.empty,
        "No valid lap durations"
    )

    require(
        not valid.duplicated(
            ["driver_number", "lap_number"]
        ).any(),
        "Duplicate lap identities"
    )

    fastest = valid.loc[
        valid["lap_duration"].eq(
            valid["lap_duration"].min()
        )
    ]

    require(
        len(fastest) == 1,
        "Fastest lap ambiguous"
    )

    fastest = fastest.iloc[0]

    require(
        abs(
            float(fastest["lap_duration"])
            - float(weather_audit["ActualFastestLap_sec"])
        ) < 0.0005,
        "Actual fastest lap mismatch"
    )

    lap_start = fastest["LapStartUTC"]

    require(
        pd.notna(lap_start),
        "Fastest lap timestamp unavailable"
    )

    lap_end = (
        lap_start
        + pd.Timedelta(
            seconds=float(fastest["lap_duration"])
        )
    )

    stint = stints.loc[
        stints["driver_number"].eq(
            fastest["driver_number"]
        )
        & stints["lap_start"].le(
            fastest["lap_number"]
        )
        & stints["lap_end"].ge(
            fastest["lap_number"]
        )
    ]

    require(
        len(stint) == 1,
        "Fastest lap stint ambiguous"
    )

    compound = str(
        stint.iloc[0]["compound"]
    ).upper()

    # Recompute actual finish window from source data.

    winner = classification.loc[
        pd.to_numeric(
            classification["position"],
            errors="coerce"
        ).eq(1)
    ]

    require(
        len(winner) == 1,
        "Winner identity ambiguous"
    )

    winner = winner.iloc[0]

    valid = valid.loc[
        valid["LapStartUTC"].notna()
    ].copy()

    valid["LapEndUTC"] = (
        valid["LapStartUTC"]
        + pd.to_timedelta(
            valid["lap_duration"], unit="s"
        )
    )

    winner_laps = valid.loc[
        valid["driver_number"].eq(
            winner["driver_number"]
        )
    ].sort_values("lap_number")

    require(
        not winner_laps.empty,
        "Winner laps unavailable"
    )

    final_lap = winner_laps.iloc[-1]

    require(
        int(final_lap["lap_number"])
        == int(winner["number_of_laps"]),
        "Winner lap count mismatch"
    )

    winner_finish = final_lap["LapEndUTC"]

    finish_message = control.loc[
        control["message"]
        .astype(str)
        .str.strip()
        .str.upper()
        .eq("SESSION FINISHED")
    ]

    require(
        len(finish_message) == 1,
        "Finish message ambiguous"
    )

    control_finish = pd.to_datetime(
        finish_message.iloc[0]["date"],
        utc=True
    )

    # Qatar-specific source consistency check.
    # No generic finish threshold is inferred.

    require(
        abs(
            (
                winner_finish - control_finish
            ).total_seconds() - 0.248
        ) < 0.001,
        "Finish cross-check differs from approved evidence"
    )

    race_end = valid["LapEndUTC"].max()

    require(
        race_end == pd.Timestamp(
            finish["LatestRecordedLapEndUTC"]
        ),
        "Race end differs from reviewed evidence"
    )

    require(
        race_end <= pd.Timestamp(
            track["ApiSessionEndUTC"]
        ),
        "Race end outside API session"
    )

    assessment = classify_dry_conditions(
        weather,
        track["ActualRaceStartUTC"],
        race_end,
        lap_start,
        lap_end,
        compound,
    )

    require(
        assessment["DryConditionsSupported"],
        "Approved dry classification no longer supported"
    )

    # User-approved Qatar classification.
    # Unknown forecast thresholds and reliability
    # scores remain unchanged.

    result = dict(weather_audit)

    result.update({
        "TrackPolicyVersion": POLICY_VERSION,

        "TrackEvidenceStatus":
            "APPROVED_AUDIT_ONLY",

        "ClassificationApproved": True,

        "ClassificationApprovalBasis":
            "User approved W01-W09 and Qatar classification",

        "RaceConditionRealized": "dry",
        "FastestLapCondition": "dry",

        "WetConditionRealizedFlag": 0,
        "FastestLapWetFlag": 0,
        "RainPaceRelevantFlag": 0,

        "FastestLapWeatherAssumption": "dry",

        "PaceRelevanceVerification":
            "DRY_CLASSIFICATION_SUPPORTED",

        "TrackWeatherWindowEndUTC":
            race_end.isoformat(),

        "TrackWeatherWindowEndBasis":
            "LATEST_RECORDED_LAP_END",

        "OfficialRaceFinishVerified": False,

        "FastestLapCompound": compound,

        "TrackEvidenceAssessment": assessment,

        "TrackEvidenceReportSHA256":
            digest(
                (
                    track_dir
                    / "track_condition_evidence.json"
                ).read_bytes()
            ),

        "FinishEvidenceReportSHA256":
            digest(
                (
                    track_dir
                    / "race_finish_evidence.json"
                ).read_bytes()
            ),

        "WetForecastThreshold_mm": None,

        "RainForecastReliabilityScore": None,
        "WetPaceReliabilityScore": None,
        "WetPenaltyMultiplier": None,

        "ReliabilityUsage": "audit_only",
        "OperationalUseAllowed": 0,
        "OperationalPredictionChanged": 0,
        "AuditOnly": 1,
    })

    return result
