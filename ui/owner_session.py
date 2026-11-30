
"""Streamlit authentication boundary."""

import streamlit as st

from f1_pipeline.owner_decisions import (
    bind_authenticated_session,
    reset_authenticated_session,
)


def authenticate_owner():

    if not st.user.is_logged_in:

        st.info(
            "Log in om het F1-dashboard te gebruiken."
        )

        if st.button(
            "Inloggen met Google",

            key="f1_owner_login",
        ):

            st.login()

        st.stop()

    try:

        allowed = st.secrets[
            "F1_AUTHORIZED_EMAILS"
        ]

        if isinstance(allowed, str):

            allowed = [
                allowed
            ]

        claims = dict(st.user)

        claims["is_logged_in"] = True

        token = bind_authenticated_session(
            claims,

            allowed,
        )

    except Exception:

        st.error(
            "Geen bevoegde gebruikerssessie."
        )

        if st.button(
            "Uitloggen",

            key="f1_owner_denied_logout",
        ):

            st.logout()

        st.stop()

    return token
