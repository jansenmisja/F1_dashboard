
"""Pure post-race KPI calculations. No I/O."""

import math
import numpy as np
import pandas as pd

CUMULATIVE_COLUMNS = (
    "Cumulative_MAE",
    "Cumulative_RMSE",
    "Cumulative_R2",
)

def offset_ape(prediction, actual, record):

    p, a, r = map(float, (
        prediction, actual, record
    ))

    if not all(
        math.isfinite(x) and x > 0
        for x in (p, a, r)
    ):
        raise ValueError("Invalid lap time")

    denominator = abs(a - r)

    if denominator == 0:
        return float("nan")

    return abs(p - a) / denominator * 100.0


def cumulative_at_event(frame, year, slug):

    d = frame.copy()

    numeric = [
        "Year",
        "Race #",
        "PredictedFastestLap_sec",
        "ActualFastestLap_sec"
    ]

    for col in numeric:
        d[col] = pd.to_numeric(
            d[col], errors="coerce"
        )

    if d[
        ["Year", "Race #", "gp_slug"]
    ].isna().any().any():
        raise ValueError("Missing event identity")

    if (
        d.duplicated(["Year", "gp_slug"]).any()
        or d.duplicated(["Year", "Race #"]).any()
    ):
        raise ValueError("Duplicate event identity")

    target = d.loc[
        d["Year"].eq(int(year))
        & d["gp_slug"].eq(str(slug))
    ]

    if len(target) != 1:
        raise ValueError("Event not unique")

    t = target.iloc[0]

    prefix = d.loc[
        d["Year"].lt(t["Year"])
        | (
            d["Year"].eq(t["Year"])
            & d["Race #"].le(t["Race #"])
        )
    ].sort_values(["Year", "Race #"])

    p = prefix[
        "PredictedFastestLap_sec"
    ].to_numpy(float)

    a = prefix[
        "ActualFastestLap_sec"
    ].to_numpy(float)

    valid = (
        np.isfinite(p)
        & np.isfinite(a)
        & (p > 0)
        & (a > 0)
    )

    p, a = p[valid], a[valid]

    if len(a) == 0:
        raise ValueError("No valid evaluated pairs")

    errors = p - a

    sse = float(np.sum(errors ** 2))
    sst = float(np.sum((a - a.mean()) ** 2))

    r2 = (
        1.0 - sse / sst
        if len(a) > 1 and sst > 0
        else float("nan")
    )

    return {
        "Cumulative_MAE":
            float(np.mean(np.abs(errors))),
        "Cumulative_RMSE":
            float(np.sqrt(np.mean(errors ** 2))),
        "Cumulative_R2": r2
    }
