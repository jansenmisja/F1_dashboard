
"""Generic event-bound post-race weather collection.

OpenF1 and Open-Meteo are contacted through fixed endpoints.

The collector never edits historical forecast inputs.

Only conservative dry classification can complete
automatically. Wet or ambiguous conditions require review.
"""

from datetime import timezone
from pathlib import Path

import hashlib
import json
import math
import time

import numpy as np
import pandas as pd
import requests

from .config import CONFIG

from .weather_track_classification import (
    classify_dry_conditions,
)

from .evidence_security import (
    validate_weather_consistency,
)


POLICY_VERSION = "generic_weather_evidence_v1"


def require(condition, message):

    if not condition:
        raise ValueError(message)


def digest(raw):

    return hashlib.sha256(
        raw
    ).hexdigest()


def utc(value):

    timestamp = pd.Timestamp(value)

    require(
        timestamp.tzinfo is not None,
        "Timezone-aware evidence required"
    )

    return timestamp.tz_convert("UTC")


def source_get(url, params, folder, name):

    with requests.get(
        url,
        params=params,
        timeout=(10, 90),
        allow_redirects=False,
        stream=True,
    ) as response:

        require(
            response.status_code == 200,
            f"Evidence HTTP {response.status_code}: {name}"
        )

        chunks = []
        size = 0

        for chunk in response.iter_content(
            chunk_size=65536
        ):

            size += len(chunk)

            require(
                size <= 10 * 1024**2,
                f"Evidence payload too large: {name}"
            )

            chunks.append(chunk)

        raw = b"".join(chunks)

        payload = json.loads(raw)

        source_url = response.url

    sha = digest(raw)

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = folder / (
        f"{name}_{sha}.json"
    )

    if path.exists():

        require(
            path.read_bytes() == raw,
            "Existing source bytes differ"
        )

    else:

        path.write_bytes(raw)

    return payload, {
        "SourceURL": source_url,
        "SourceSHA256": sha,
        "RawFile": path.name,

        "RetrievedAtUTC":
            pd.Timestamp.now(
                tz="UTC"
            ).isoformat(),
    }


def read_verified_start(link):

    audit = pd.read_csv(
        CONFIG.timing_evaluation_path
    )

    matched = audit.loc[
        audit["RunID"].astype(str)
        .eq(link["RunID"])
    ]

    require(
        not matched.empty,
        "Verified actual-start evidence required"
    )

    row = matched.iloc[-1]

    require(
        str(row["race_event_id"])
        == link["race_event_id"]

        and str(row["PredictionRowHash"])
        == link["PredictionRowHash"],

        "Actual-start identity mismatch"
    )

    require(
        row["TimingEvidenceClass"]
        == "actual_start_timing_pass",

        "Actual-start timing not validated"
    )

    return utc(
        row["ActualRaceStartUTC"]
    )


def resolve_session(sessions, year, start):

    frame = pd.DataFrame(sessions)

    require(
        not frame.empty,
        "No OpenF1 race sessions returned"
    )

    frame["StartUTC"] = pd.to_datetime(
        frame["date_start"],
        utc=True,
        format="ISO8601",
        errors="raise",
    )

    frame["EndUTC"] = pd.to_datetime(
        frame["date_end"],
        utc=True,
        format="ISO8601",
        errors="raise",
    )

    matched = frame.loc[
        pd.to_numeric(
            frame["year"],
            errors="coerce"
        ).eq(year)

        & frame["session_name"].eq("Race")

        & frame["StartUTC"].le(start)

        & frame["EndUTC"].ge(start)
    ]

    require(
        len(matched) == 1,
        "Race session identity not unique"
    )

    return matched.iloc[0]


def validate_session_frames(
    frames,
    session_key,
    meeting_key,
):

    for endpoint, frame in frames.items():

        require(
            not frame.empty,
            f"No records: {endpoint}"
        )

        require(
            pd.to_numeric(
                frame["session_key"],
                errors="coerce"
            ).eq(session_key).all(),

            f"Session mismatch: {endpoint}"
        )

        if "meeting_key" in frame.columns:

            require(
                pd.to_numeric(
                    frame["meeting_key"],
                    errors="coerce"
                ).eq(meeting_key).all(),

                f"Meeting mismatch: {endpoint}"
            )


def derive_track_evidence(
    frames,
    start,
    session_end,
    expected_actual,
):

    laps = frames["laps"].copy()

    laps["lap_duration"] = pd.to_numeric(
        laps["lap_duration"],
        errors="coerce",
    )

    laps["lap_number"] = pd.to_numeric(
        laps["lap_number"],
        errors="coerce",
    )

    laps["LapStartUTC"] = pd.to_datetime(
        laps["date_start"],
        utc=True,
        format="ISO8601",
        errors="coerce",
    )

    valid = laps.loc[
        np.isfinite(laps["lap_duration"])

        & laps["lap_duration"].gt(0)

        & laps["LapStartUTC"].notna()
    ].copy()

    require(
        not valid.empty,
        "Valid timed race laps unavailable"
    )

    require(
        not valid.duplicated(
            ["driver_number", "lap_number"]
        ).any(),

        "Duplicate timed lap identity"
    )

    valid["LapEndUTC"] = (
        valid["LapStartUTC"]

        + pd.to_timedelta(
            valid["lap_duration"],
            unit="s",
        )
    )

    fastest = valid.loc[
        valid["lap_duration"].eq(
            valid["lap_duration"].min()
        )
    ]

    require(
        len(fastest) == 1,
        "Fastest lap identity ambiguous"
    )

    fastest = fastest.iloc[0]

    require(
        abs(
            float(fastest["lap_duration"])

            - float(expected_actual)
        ) < 0.000501,

        "OpenF1 fastest lap differs "
        "from canonical actual"
    )

    results = frames[
        "session_result"
    ].copy()

    winner = results.loc[
        pd.to_numeric(
            results["position"],
            errors="coerce"
        ).eq(1)
    ]

    require(
        len(winner) == 1,
        "Winner identity ambiguous"
    )

    winner = winner.iloc[0]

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

    controls = frames["race_control"]

    finish = controls.loc[
        controls["message"]
        .astype(str)
        .str.upper()
        .str.strip()
        .eq("SESSION FINISHED")
    ]

    require(
        len(finish) == 1,
        "Race Control finish ambiguous"
    )

    official_message_time = utc(
        finish.iloc[0]["date"]
    )

    winner_finish = (
        final_lap["LapEndUTC"]
    )

    # New conservative cross-source guard.
    # This is NOT a historical FIA rule.

    require(
        abs(
            (
                winner_finish
                - official_message_time
            ).total_seconds()
        ) <= 5,

        "Race finish sources do not agree"
    )

    # Limit latest lap to classified race laps.

    classified = results[
        ["driver_number", "number_of_laps"]
    ].copy()

    require(
        classified["driver_number"].is_unique,
        "Driver classification ambiguous"
    )

    race_laps = valid.merge(
        classified,
        on="driver_number",
        how="inner",
        validate="many_to_one",
    )

    race_laps = race_laps.loc[
        race_laps["lap_number"]
        <= race_laps["number_of_laps"]
    ]

    require(
        not race_laps.empty,
        "Classified race laps unavailable"
    )

    end = race_laps[
        "LapEndUTC"
    ].max()

    require(
        start < end <= session_end,
        "Actual race window invalid"
    )

    stints = frames["stints"]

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
        "Fastest lap tyre evidence ambiguous"
    )

    compound = str(
        stint.iloc[0]["compound"]
    ).upper()

    assessment = classify_dry_conditions(
        frames["weather"],

        start,
        end,

        fastest["LapStartUTC"],
        fastest["LapEndUTC"],

        compound,
    )

    return {
        "ActualRaceStartUTC":
            start.isoformat(),

        "TrackWeatherWindowEndUTC":
            end.isoformat(),

        "WinnerFinishEstimateUTC":
            winner_finish.isoformat(),

        "RaceControlFinishUTC":
            official_message_time.isoformat(),

        "FastestLapStartUTC":
            fastest["LapStartUTC"].isoformat(),

        "FastestLapEndUTC":
            fastest["LapEndUTC"].isoformat(),

        "FastestLapDriver":
            int(fastest["driver_number"]),

        "FastestLapNumber":
            int(fastest["lap_number"]),

        "FastestLapCompound": compound,

        "TrackEvidenceAssessment":
            assessment,
    }


def reconstruct_meteorology(
    payload,
    start,
    end,
):

    require(
        int(
            payload["utc_offset_seconds"]
        ) == 0,

        "Non-UTC meteorological response"
    )

    units = payload["hourly_units"]

    require(
        units["rain"] == "mm"

        and units["precipitation"] == "mm"

        and units["temperature_2m"] == "°C"

        and units["relative_humidity_2m"] == "%",

        "Unexpected weather units"
    )

    hourly = pd.DataFrame(
        payload["hourly"]
    )

    hourly["TimestampUTC"] = pd.to_datetime(
        hourly["time"],
        utc=True,
        format="ISO8601",
        errors="raise",
    )

    hourly = hourly.sort_values(
        "TimestampUTC"
    )

    require(
        hourly["TimestampUTC"].is_unique,
        "Duplicate meteorological timestamp"
    )

    # Open-Meteo hourly rain is the accumulation
    # during the preceding hour.
    #
    # Preserve the approved historical Qatar
    # reconstruction separately.

    coverage = 0.0

    rain = 0.0
    precipitation = 0.0

    for _, row in hourly.iterrows():

        right = row["TimestampUTC"]

        left = right - pd.Timedelta(
            hours=1
        )

        overlap = (
            min(right, end)

            - max(left, start)
        ).total_seconds()

        if overlap <= 0:
            continue

        r = float(row["rain"])

        p = float(row["precipitation"])

        require(
            math.isfinite(r)
            and math.isfinite(p)

            and 0 <= r <= p,

            "Missing or invalid rainfall evidence"
        )

        fraction = overlap / 3600

        rain += r * fraction

        precipitation += p * fraction

        coverage += overlap

    expected = (
        end - start
    ).total_seconds()

    require(
        abs(coverage - expected) < 0.001,

        "Incomplete meteorological coverage"
    )

    selected = hourly.loc[
        hourly["TimestampUTC"].ge(start)

        & hourly["TimestampUTC"].lt(end)
    ]

    require(
        not selected.empty,
        "No temperature/humidity samples"
    )

    temp = pd.to_numeric(
        selected["temperature_2m"],
        errors="coerce",
    )

    humidity = pd.to_numeric(
        selected["relative_humidity_2m"],
        errors="coerce",
    )

    require(
        np.isfinite(temp).all()

        and np.isfinite(humidity).all()

        and humidity.between(
            0, 100
        ).all(),

        "Invalid temperature or humidity"
    )

    return {
        "R_rain_sum_actual_api": rain,

        "PrecipitationActual_mm":
            precipitation,

        "R_airtemp_mean_actual_api":
            float(temp.mean()),

        "R_airtemp_max_actual_api":
            float(temp.max()),

        "R_humidity_mean_actual_api":
            float(humidity.mean()),

        "CoverageMinutes":
            coverage / 60,
    }


def collect_generic_weather(
    row,
    link,
    timing,
    folder,
):

    require(
        timing["TimingEvidenceClass"]
        == "actual_start_timing_pass",

        "Verified timing evidence required"
    )

    start = read_verified_start(link)

    year = int(row["Year"])

    folder = Path(folder)

    raw_folder = folder / "generic_sources"

    sources = {}

    payload, source = source_get(
        "https://api.openf1.org/v1/sessions",

        {
            "year": year,
            "session_name": "Race",
        },

        raw_folder,

        "sessions",
    )

    sources["sessions"] = source

    race = resolve_session(
        payload, year, start
    )

    def normalized(value):

        return "".join(

            char

            for char in str(value).casefold()

            if char.isalnum()
        )

    canonical_names = {

        normalized(row.get(name, ""))

        for name in (
            "gp_slug",
            "Circuit",
            "CircuitLayoutSlug",
        )

        if pd.notna(row.get(name))
    }

    session_names = {

        normalized(race.get(name, ""))

        for name in (
            "circuit_short_name",
            "location",
        )

        if pd.notna(race.get(name))
    }

    canonical_names.discard("")
    session_names.discard("")

    require(
        bool(
            canonical_names & session_names
        ),

        "OpenF1 circuit identity requires review"
    )

    session_key = int(
        race["session_key"]
    )

    meeting_key = int(
        race["meeting_key"]
    )

    frames = {}

    for endpoint in (
        "weather",
        "laps",
        "stints",
        "race_control",
        "session_result",
    ):

        time.sleep(0.35)

        payload, source = source_get(
            "https://api.openf1.org/v1/"
            + endpoint,

            {
                "session_key": session_key
            },

            raw_folder,

            endpoint,
        )

        sources[endpoint] = source

        frames[endpoint] = (
            pd.DataFrame(payload)
        )

    validate_session_frames(
        frames,
        session_key,
        meeting_key,
    )

    track = derive_track_evidence(
        frames,

        start,

        race["EndUTC"],

        row["ActualFastestLap_sec"],
    )

    # Retrieve explicit canonical planned window
    # and circuit coordinates.
    #
    # No inferred defaults if the schema differs.

    def field(names):

        matches = [

            name

            for name in names

            if name in row.index

            and pd.notna(row[name])
        ]

        require(
            len(matches) >= 1,

            "Missing canonical weather input: "
            + str(names)
        )

        values = {
            str(row[name])

            for name in matches
        }

        require(
            len(values) == 1,

            "Conflicting canonical weather inputs"
        )

        return row[matches[0]]

    planned_start = utc(
        field([
            "R_window_start_utc",
            "R_window_start_UTC",
        ])
    )

    planned_end = utc(
        field([
            "R_window_end_utc",
            "R_window_end_UTC",
        ])
    )

    latitude = float(
        field([
            "Latitude",
            "latitude",
            "Lat",
        ])
    )

    longitude = float(
        field([
            "Longitude",
            "longitude",
            "Lon",
        ])
    )

    require(
        -90 <= latitude <= 90

        and -180 <= longitude <= 180,

        "Invalid circuit coordinates"
    )

    require(
        planned_start < planned_end,

        "Invalid planned race window"
    )

    meteo, source = source_get(
        "https://archive-api.open-meteo.com/v1/archive",

        {
            "latitude": latitude,

            "longitude": longitude,

            "start_date":
                planned_start.date().isoformat(),

            "end_date":
                (
                    planned_end

                    + pd.Timedelta(hours=1)
                ).date().isoformat(),

            "hourly":
                "temperature_2m,"
                "relative_humidity_2m,"
                "precipitation,rain",

            "timezone": "UTC",
        },

        raw_folder,

        "open_meteo",
    )

    sources["open_meteo"] = source

    returned_lat = float(
        meteo["latitude"]
    )

    returned_lon = float(
        meteo["longitude"]
    )

    p1 = math.radians(latitude)
    p2 = math.radians(returned_lat)

    dl = math.radians(
        returned_lon - longitude
    )

    dp = p2 - p1

    a = (
        math.sin(dp / 2)**2

        + math.cos(p1)
        * math.cos(p2)
        * math.sin(dl / 2)**2
    )

    grid_distance_km = (
        6371.0 * 2

        * math.asin(
            math.sqrt(
                min(1.0, max(0.0, a))
            )
        )
    )

    require(
        grid_distance_km <= 35.0,

        "Meteorological grid too far from circuit"
    )

    weather = reconstruct_meteorology(
        meteo,

        planned_start,
        planned_end,
    )

    result = {
        "PolicyVersion": POLICY_VERSION,

        "race_event_id":
            link["race_event_id"],

        "RunID":
            link["RunID"],

        "PredictionRowHash":
            link["PredictionRowHash"],

        "Sources": sources,

        "SessionKey": session_key,

        "MeetingKey": meeting_key,

        "WeatherGridDistanceKm":
            grid_distance_km,

        "WeatherGridLatitude":
            returned_lat,

        "WeatherGridLongitude":
            returned_lon,

        "R_rain_sum_forecast":
            float(row["R_rain_sum"]),

        "R_airtemp_mean_forecast":
            float(row["R_airtemp_mean"]),

        "R_airtemp_max_forecast":
            float(row["R_airtemp_max"]),

        "R_humidity_mean_forecast":
            float(row["R_humidity_mean"]),

        **weather,

        **track,

        "MeteorologicalVerification":
            "SOURCE_RECONSTRUCTION_VALIDATED",

        "OfficialRaceFinishVerified": False,

        "RainForecastReliabilityScore": None,

        "WetPaceReliabilityScore": None,

        "WetPenaltyMultiplier": None,

        "WetForecastThreshold_mm": None,

        "ReliabilityUsage": "audit_only",

        "OperationalUseAllowed": 0,

        "OperationalPredictionChanged": 0,

        "AuditOnly": 1,
    }

    result["RainForecastError_mm"] = (
        result["R_rain_sum_actual_api"]

        - result["R_rain_sum_forecast"]
    )

    result["RainForecastAbsError_mm"] = abs(
        result["RainForecastError_mm"]
    )

    dry = (
        track["TrackEvidenceAssessment"]
        ["DryConditionsSupported"]

        and weather["R_rain_sum_actual_api"]
        == 0

        and weather["PrecipitationActual_mm"]
        == 0
    )

    result.update({
        "ClassificationApproved":
            bool(dry),

        "RaceConditionRealized":
            "dry" if dry else "UNCONFIRMED",

        "FastestLapCondition":
            "dry" if dry else "UNCONFIRMED",

        "WetConditionRealizedFlag":
            0 if dry else None,

        "FastestLapWetFlag":
            0 if dry else None,

        "RainPaceRelevantFlag":
            0 if dry else None,

        "PaceRelevanceVerification":
            "DRY_CLASSIFICATION_SUPPORTED"
            if dry

            else "MANUAL_REVIEW_REQUIRED",
    })

    validate_weather_consistency(result)

    return result
