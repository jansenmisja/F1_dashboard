
"""Streamlit presentation only.

Canonical business logic remains in f1_pipeline.
No direct CSV mutations.
No prediction reruns.
"""

import math

import pandas as pd
import streamlit as st

from f1_pipeline.post_race_workflow import (
    evaluate_post_race,
    get_post_race_workflow_status,
)

from f1_pipeline.weather_track_classification import (
    finalize_qatar_weather,
)


AUDIT_LABELS = {
    "realized_forward_evaluation":
        "Realized forward evaluation",

    "actual_rain_verification":
        "Weather en rain verification",

    "opportunity_window_learning":
        "Opportunity-window learning",

    "cohort_audit":
        "Cohort audit",

    "audit_feature_registry":
        "Feature monitoring",

    "forward_evidence_alerting":
        "Forward evidence alerting",

    "recordlap_control":
        "Circuitrecordcontrole",
}


def phase_states(race_status, workflow_complete):

    prediction_ready = {
        "prediction_ready",
        "predicted",
        "evaluated",
    }

    predicted = {
        "predicted",
        "evaluated",
    }

    return {
        "preparation":
            race_status in prediction_ready,

        "prediction":
            race_status in predicted,

        "evaluation":
            race_status == "evaluated",

        "workflow":
            bool(workflow_complete),
    }


def resolve_actual(
    race_status,
    stored_actual,
    entered_actual,
):

    value = (
        stored_actual
        if race_status == "evaluated"
        else entered_actual
    )

    try:

        actual = float(value)

    except (TypeError, ValueError):

        return None

    if not math.isfinite(actual) or actual <= 0:

        return None

    return actual


def evaluation_allowed(
    race_status,
    actual,
):

    return bool(
        race_status in {
            "predicted",
            "evaluated",
        }

        and actual is not None

        and math.isfinite(float(actual))

        and float(actual) > 0
    )


def qatar_weather_adapter(weather, folder):

    return finalize_qatar_weather(
        weather,
        folder / "track_evidence",
    )


def render_current_race_page(
    df_overview,
    year,
    gp_slug,
    race_status,
    *,
    weather_evidence_dir=None,
):

    year = int(year)

    gp_slug = str(gp_slug)

    key_prefix = (
        f"current_race_{year}_{gp_slug}"
    )

    st.header("Huidige race")

    st.caption(
        f"{year} · {gp_slug} · "
        f"RaceStatus: {race_status or 'not_created'}"
    )

    selected = df_overview.loc[
        pd.to_numeric(
            df_overview["Year"],
            errors="coerce",
        ).eq(year)

        & df_overview["gp_slug"]
        .astype(str)
        .eq(gp_slug)
    ]

    if len(selected) != 1:

        st.info(
            "Maak eerst de race aan via Event setup."
        )

        return

    row = selected.iloc[0]

    try:

        status = get_post_race_workflow_status(
            year,
            gp_slug,
        )

    except Exception as exc:

        st.error(
            "Workflowstatus kan niet veilig "
            "worden vastgesteld."
        )

        with st.expander("Technische details"):

            st.exception(exc)

        return

    phases = phase_states(
        race_status,
        status["WorkflowComplete"],
    )

    columns = st.columns(3)

    columns[0].metric(
        "1. Voorbereiden",
        "Gereed"
        if phases["preparation"]
        else "Open",
    )

    columns[1].metric(
        "2. Voorspelling",
        "Gereed"
        if phases["prediction"]
        else "Open",
    )

    columns[2].metric(
        "3. Evalueren",
        "Gereed"
        if phases["workflow"]
        else "Open",
    )

    if race_status not in {
        "predicted",
        "evaluated",
    }:

        st.info(
            "Gebruik de bestaande pre-race tabbladen "
            "voor voorbereiding en definitieve voorspelling."
        )

        return

    st.divider()

    st.subheader("3. Evalueren")

    if race_status == "evaluated":

        entered_actual = None

        stored_actual = row.get(
            "ActualFastestLap_sec"
        )

        st.metric(
            "Opgeslagen actual (sec)",
            f"{float(stored_actual):.3f}",
        )

        st.caption(
            "De actual is reeds canonical opgeslagen. "
            "Deze actie vult alleen de post-race "
            "workflow en beschikbare evidence aan."
        )

    else:

        stored_actual = None

        entered_actual = st.number_input(
            "Actual fastest lap (sec)",

            min_value=0.0,

            value=0.0,

            step=0.001,

            format="%.3f",

            key=key_prefix + "_actual",
        )

    actual = resolve_actual(
        race_status,
        stored_actual,
        entered_actual,
    )

    collect_evidence = st.checkbox(
        "Beschikbare post-race evidence ophalen",

        value=True,

        key=key_prefix + "_collect_evidence",

        help=(
            "De service zoekt naar racegebonden "
            "weergegevens. Onvoldoende bewijs "
            "blijft zichtbaar als blocker."
        ),
    )

    if weather_evidence_dir is not None:

        st.caption(
            "Evidence wordt per race opgeslagen. "
            "Historische voorspellingen blijven intact."
        )

    allowed = evaluation_allowed(
        race_status,
        actual,
    )

    label = (
        "Bevestig en evalueer race"
        if race_status == "predicted"
        else "Verwerk aanvullende post-race audits"
    )

    if st.button(
        label,

        type="primary",

        disabled=not allowed,

        key=key_prefix + "_evaluate",
    ):

        try:

            with st.spinner(
                "Canonical evaluatie en audits verwerken..."
            ):

                result = evaluate_post_race(
                    year,
                    gp_slug,
                    actual,

                    weather_evidence_dir=(
                        weather_evidence_dir
                        if collect_evidence
                        else None
                    ),
                )

            st.session_state[
                key_prefix + "_result"
            ] = result

        except Exception as exc:

            st.error(
                "Post-race workflow mislukt/geblokkeerd."
            )

            with st.expander(
                "Technische details"
            ):

                st.exception(exc)

        else:

            st.rerun()

    st.divider()

    if race_status == "evaluated":

        render_owner_approvals(
            year,
            gp_slug,
        )

    st.subheader("Verplichte post-race audits")

    statuses = status["AuditStatus"]

    passed = sum(
        statuses.get(name) == "PASS"
        for name in AUDIT_LABELS
    )

    st.progress(
        passed / len(AUDIT_LABELS)
    )

    st.write(
        f"**{passed}/{len(AUDIT_LABELS)} audits afgerond**"
    )

    for field, label in AUDIT_LABELS.items():

        value = statuses.get(
            field, "NOT_RECORDED"
        )

        marker = (
            "✅" if value == "PASS"
            else "⏳"
        )

        st.write(
            f"{marker} {label}: {value}"
        )

    if status["WorkflowComplete"]:

        st.success(
            "Raceworkflow afgerond volgens G01-G12."
        )

    else:

        st.warning(
            "Raceworkflow nog niet volledig afgerond."
        )

        for blocker in status["Blockers"]:

            st.write(
                f"• {blocker}"
            )

    if status["RevisionNumber"] is not None:

        st.caption(
            f"Workflowrevision: "
            f"{status['RevisionNumber']}"
        )

    record = status.get("RecordLapControl")

    if record is not None:

        st.write(
            "**Circuitrecord:**",
            record.get("Decision"),
        )

        if record.get("NewRecordLap_sec") is not None:

            st.write(
                f"Actuele auditreferentie: "
                f"{float(record['NewRecordLap_sec']):.3f} s"
            )

    st.info(
        "Promotion-grade evidence: niet bevestigd. "
        "Automatische promotie en retraining uitgeschakeld."
    )

    if race_status == "evaluated":

        st.subheader("Race KPI's")

        metrics = st.columns(3)

        def display_value(field, suffix=""):

            value = row.get(field)

            if pd.isna(value):
                return "—"

            return f"{float(value):.3f}{suffix}"

        metrics[0].metric(
            "GBR APE",
            display_value("APE_pct", "%"),
        )

        metrics[1].metric(
            "Cumulative MAE",
            display_value(
                "Cumulative_MAE", " s"
            ),
        )

        metrics[2].metric(
            "Cumulative R²",
            display_value("Cumulative_R2"),
        )


# Optional owner-only review interface.
from ui.owner_approvals import (
    render_owner_approvals,
)
