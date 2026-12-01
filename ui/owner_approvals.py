
"""UI-only owner proposal review."""

import streamlit as st

from f1_pipeline.owner_decisions import (
    require_principal,
)

from f1_pipeline.owner_proposals import (
    record_proposal,
    feature_proposal,
    submit_proposal,
)


def render_owner_approvals(
    year,
    slug,
):

    with st.expander(
        "Bijzondere goedkeuringen",

        expanded=False,
    ):

        try:

            require_principal()

        except ValueError:

            st.caption(
                "Alleen beschikbaar voor "
                "bevoegde ingelogde gebruikers."
            )

            return

        prefix = (
            f"owner_approval_{year}_{slug}"
        )

        proposal_type = st.selectbox(
            "Type goedkeuring",

            [
                "Circuitrecord",
                "Feature-review alert",
            ],

            key=prefix + "_type",
        )

        if proposal_type == "Circuitrecord":

            value = st.text_input(
                "Officiële FIA Fastest Laps PDF-URL",

                key=prefix + "_source",
            )

        else:

            value = st.text_input(
                "Canonieke featurenaam",

                key=prefix + "_feature",
            )

        proposal_key = (
            prefix + "_proposal"
        )

        if st.button(
            "Valideer voorstel",

            key=prefix + "_prepare",

            disabled=not bool(value.strip()),
        ):

            st.session_state.pop(
                proposal_key,
                None,
            )

            try:

                if proposal_type == "Circuitrecord":

                    proposal = record_proposal(
                        year,

                        slug,

                        value.strip(),
                    )

                else:

                    proposal = feature_proposal(
                        year,

                        slug,

                        value.strip(),
                    )

                st.session_state[
                    proposal_key
                ] = proposal

            except Exception as exc:

                st.error(str(exc))

        proposal = st.session_state.get(
            proposal_key
        )

        if proposal is None:
            return

        expected_purpose = (
            "CIRCUIT_RECORD_UPDATE"

            if proposal_type == "Circuitrecord"

            else "FEATURE_REVIEW_ALERT"
        )

        expected_value = (
            proposal.get("SourceURL")

            if proposal_type == "Circuitrecord"

            else proposal.get("FeatureName")
        )

        if (
            proposal["Purpose"] != expected_purpose

            or expected_value != value.strip()
        ):

            st.session_state.pop(
                proposal_key,
                None,
            )

            st.warning(
                "Invoer gewijzigd. "
                "Valideer het voorstel opnieuw."
            )

            return

        st.json(proposal)

        st.caption(
            "De service valideert alle evidence "
            "opnieuw voordat de beslissing "
            "transactioneel wordt verwerkt."
        )

        st.write(
            "**Wil je dit voorstel goedkeuren?**"
        )

        yes, no = st.columns(2)

        approve = yes.button(
            "Ja",

            key=prefix + "_yes",

            type="primary",
        )

        decline = no.button(
            "Nee",

            key=prefix + "_no",
        )

        if approve or decline:

            try:

                result = submit_proposal(
                    year,

                    slug,

                    proposal,

                    "YES" if approve else "NO",
                )

                st.session_state.pop(
                    proposal_key,
                    None,
                )

                st.session_state[
                    prefix + "_result"
                ] = result

                st.rerun()

            except Exception as exc:

                st.error(
                    "Beslissing niet verwerkt: "
                    + str(exc)
                )
