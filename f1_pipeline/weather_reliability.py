
"""Audit-only historical weather verification.

Rain forecast error follows the recovered historical
contract: actual minus forecast.

Historical reconstruction is not direct track observation.
No operational feature or model changes.
"""

import hashlib
import json
import math

from pathlib import Path

import pandas as pd
import numpy as np


WEATHER_POLICY_VERSION = (
    "weather_reconstruction_v1"
)


def finite(value, name, minimum=None, maximum=None):

    value = float(value)

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")

    if minimum is not None and value < minimum:
        raise ValueError(f"{name} below minimum")

    if maximum is not None and value > maximum:
        raise ValueError(f"{name} above maximum")

    return value


def rain_metrics(forecast, actual):

    forecast = finite(
        forecast, "Forecast rain", minimum=0
    )

    actual = finite(
        actual, "Historical rain", minimum=0
    )

    error = actual - forecast

    return {
        "R_rain_sum_forecast": round(forecast, 3),
        "R_rain_sum_actual_api": round(actual, 3),
        "RainForecastError_mm": round(error, 3),
        "RainForecastAbsError_mm": round(abs(error), 3),
        "RainOverforecastFlag": int(error < -1e-9),
        "RainUnderforecastFlag": int(error > 1e-9),
    }


def utc(value):

    t = pd.Timestamp(value)

    if pd.isna(t) or t.tzinfo is None:
        raise ValueError("Timezone-aware timestamp required")

    return t.tz_convert("UTC")


def reconstruct_window(payload, start, end):

    start = utc(start)
    end = utc(end)

    if end <= start:
        raise ValueError("Invalid weather window")

    if payload.get("utc_offset_seconds") != 0:
        raise ValueError("UTC source required")

    units = payload["hourly_units"]

    expected_units = {
        "temperature_2m": "°C",
        "relative_humidity_2m": "%",
        "precipitation": "mm",
        "rain": "mm",
    }

    for col, expected in expected_units.items():

        if units.get(col) != expected:
            raise ValueError(
                f"Unexpected weather unit: {col}"
            )

    hourly = pd.DataFrame(payload["hourly"])

    hourly["TimestampUTC"] = pd.to_datetime(
        hourly["time"], utc=True, errors="raise"
    )

    if hourly["TimestampUTC"].duplicated().any():
        raise ValueError("Duplicate weather timestamps")

    hourly = hourly.sort_values("TimestampUTC")

    for col in expected_units:

        hourly[col] = pd.to_numeric(
            hourly[col], errors="coerce"
        )

    hourly["BlockEndUTC"] = hourly["TimestampUTC"]

    hourly["BlockStartUTC"] = (
        hourly["BlockEndUTC"]
        - pd.Timedelta(hours=1)
    )

    hourly["OverlapMinutes"] = hourly.apply(
        lambda row: max(
            0.0,
            (
                min(row["BlockEndUTC"], end)
                - max(row["BlockStartUTC"], start)
            ).total_seconds() / 60
        ),
        axis=1
    )

    selected = hourly.loc[
        hourly["OverlapMinutes"].gt(0)
    ].copy()

    expected_minutes = (
        end - start
    ).total_seconds() / 60

    coverage = selected["OverlapMinutes"].sum()

    if abs(coverage - expected_minutes) > 1e-6:
        raise ValueError("Incomplete rain coverage")

    rain_values = selected[
        ["rain", "precipitation"]
    ].to_numpy(float)

    if not np.isfinite(rain_values).all():
        raise ValueError("Missing or invalid rain values")

    if (rain_values < 0).any():
        raise ValueError("Negative precipitation")

    if (
        selected["rain"]
        > selected["precipitation"] + 1e-9
    ).any():
        raise ValueError(
            "Rain exceeds total precipitation"
        )

    if len(selected) > 1:

        gaps = selected["TimestampUTC"].diff().dropna()

        if not gaps.eq(
            pd.Timedelta(hours=1)
        ).all():
            raise ValueError("Non-contiguous weather blocks")

    rain = (
        selected["rain"]
        * selected["OverlapMinutes"] / 60
    ).sum()

    precipitation = (
        selected["precipitation"]
        * selected["OverlapMinutes"] / 60
    ).sum()

    samples = hourly.loc[
        hourly["TimestampUTC"].ge(start)
        & hourly["TimestampUTC"].lt(end)
    ]

    if samples.empty:
        raise ValueError("No weather samples")

    temp = samples["temperature_2m"].to_numpy(float)
    humidity = samples["relative_humidity_2m"].to_numpy(float)

    if not np.isfinite(temp).all():
        raise ValueError("Invalid temperature values")

    if not np.isfinite(humidity).all():
        raise ValueError("Invalid humidity values")

    if ((humidity < 0) | (humidity > 100)).any():
        raise ValueError("Humidity outside valid range")

    return {
        "WindowStartUTC": start.isoformat(),
        "WindowEndUTC": end.isoformat(),

        "CoverageMinutes": float(coverage),

        "HistoricalRain_mm": round(float(rain), 3),

        "HistoricalPrecipitation_mm":
            round(float(precipitation), 3),

        "HistoricalAirTempMean_C":
            round(float(temp.mean()), 3),

        "HistoricalAirTempMax_C":
            round(float(temp.max()), 3),

        "HistoricalHumidityMean_pct":
            round(float(humidity.mean()), 3),

        "PartialHourProrationUsed": bool(
            selected["OverlapMinutes"].lt(60).any()
        ),
    }


def build_weather_audit(
    event_row,
    evidence_path,
    raw_path,
    prediction_link,
    timing_evidence,
):

    evidence_path = Path(evidence_path)
    raw_path = Path(raw_path)

    evidence = json.loads(
        evidence_path.read_text(encoding="utf-8")
    )

    raw = raw_path.read_bytes()

    actual_hash = hashlib.sha256(raw).hexdigest()

    if actual_hash != evidence["SourceSHA256"]:
        raise ValueError("Weather source hash mismatch")

    payload = json.loads(raw)

    event_id = (
        f"{int(event_row['Year'])}_"
        f"{event_row['gp_slug']}"
    )

    if evidence["race_event_id"] != event_id:
        raise ValueError("Weather event mismatch")

    if prediction_link["race_event_id"] != event_id:
        raise ValueError("Prediction event mismatch")

    if not prediction_link[
        "ImmutablePredictionVerified"
    ]:
        raise ValueError("Prediction not verified")

    if timing_evidence["TimingEvidenceClass"] != (
        "actual_start_timing_pass"
    ):
        raise ValueError("Timing evidence not passed")

    if timing_evidence["PredictionRunID"] != (
        prediction_link["RunID"]
    ):
        raise ValueError("Timing RunID mismatch")

    if timing_evidence["OriginalPredictionRowHash"] != (
        prediction_link["PredictionRowHash"]
    ):
        raise ValueError("Timing prediction hash mismatch")

    # Exact requested coordinates must match
    # the stored prediction context.

    for column, key in [
        ("Latitude", "LatitudeRequested"),
        ("Longitude", "LongitudeRequested"),
    ]:

        if not math.isclose(
            float(event_row[column]),
            float(evidence[key]),
            abs_tol=1e-6,
            rel_tol=0,
        ):
            raise ValueError(
                "Requested coordinate mismatch"
            )

    # Returned coordinates are retained as
    # provenance, not assumed to be exact circuit
    # observations.

    latitude = finite(
        payload["latitude"],
        "Returned latitude", -90, 90
    )

    longitude = finite(
        payload["longitude"],
        "Returned longitude", -180, 180
    )

    if not math.isclose(
        latitude,
        float(evidence["LatitudeReturned"]),
        abs_tol=1e-6,
        rel_tol=0
    ):
        raise ValueError("Returned latitude mismatch")

    if not math.isclose(
        longitude,
        float(evidence["LongitudeReturned"]),
        abs_tol=1e-6,
        rel_tol=0
    ):
        raise ValueError("Returned longitude mismatch")

    for field in [
        "R_airtemp_mean",
        "R_airtemp_max",
        "R_humidity_mean",
        "R_rain_sum"
    ]:

        if not math.isclose(
            float(event_row[field]),
            float(evidence["OriginalForecast"][field]),
            abs_tol=1e-9,
            rel_tol=0,
        ):
            raise ValueError(
                f"Original forecast mismatch: {field}"
            )

    start = utc(event_row["R_window_start_utc"])
    end = utc(event_row["R_window_end_utc"])

    historical = reconstruct_window(
        payload, start, end
    )

    # Independently reproduce previously
    # prepared weather evidence.

    saved = evidence["PlannedWindowHistorical"]

    for field, value in historical.items():

        if value != saved[field]:
            raise ValueError(
                f"Weather reconstruction mismatch: {field}"
            )

    rain = rain_metrics(
        event_row["R_rain_sum"],
        historical["HistoricalRain_mm"]
    )

    return {
        "PolicyVersion": WEATHER_POLICY_VERSION,
        "race_event_id": event_id,

        "RunID": prediction_link["RunID"],

        "PredictionRowHash":
            prediction_link["PredictionRowHash"],

        "WeatherSource": evidence["SourceURL"],
        "WeatherSourceSHA256": actual_hash,

        "WeatherActualSourceMode":
            "open_meteo_historical_reconstruction",

        "R_window_start_utc": start.isoformat(),
        "R_window_end_utc": end.isoformat(),

        "CoverageMinutes":
            historical["CoverageMinutes"],

        **rain,

        "RainErrorSignConvention":
            "actual_minus_forecast",

        "R_airtemp_mean_forecast":
            float(event_row["R_airtemp_mean"]),

        "R_airtemp_mean_actual_api":
            historical["HistoricalAirTempMean_C"],

        "R_airtemp_max_forecast":
            float(event_row["R_airtemp_max"]),

        "R_airtemp_max_actual_api":
            historical["HistoricalAirTempMax_C"],

        "R_humidity_mean_forecast":
            float(event_row["R_humidity_mean"]),

        "R_humidity_mean_actual_api":
            historical["HistoricalHumidityMean_pct"],

        "ActualFastestLap_sec":
            float(event_row["ActualFastestLap_sec"]),

        "PredictedFastestLap_sec":
            float(event_row["PredictedFastestLap_sec"]),

        "RaceConditionRealized": "UNCONFIRMED",
        "FastestLapCondition": "UNCONFIRMED",

        "WetConditionRealizedFlag": None,
        "FastestLapWetFlag": None,
        "RainPaceRelevantFlag": None,

        "WetForecastThreshold_mm": None,

        "RainForecastReliabilityScore": None,
        "WetPaceReliabilityScore": None,
        "WetPenaltyMultiplier": None,

        "MeteorologicalVerification":
            "SOURCE_RECONSTRUCTION_VALIDATED",

        "PaceRelevanceVerification":
            "MISSING_TRACK_EVIDENCE",

        "ReliabilityUsage": "audit_only",

        "OperationalUseAllowed": 0,
        "OperationalPredictionChanged": 0,
        "AuditOnly": 1,
    }
