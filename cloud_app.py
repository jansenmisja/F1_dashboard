
import streamlit as st

from ui.owner_session import (
    authenticate_owner,
    reset_authenticated_session,
)

from f1_pipeline.owner_decisions import (
    require_principal,
)

st.set_page_config(
    page_title="F1 Login Validation",
    page_icon="🏁",
)

st.title("F1 Dashboard — Login Validation")

st.caption(
    "Geïsoleerde testomgeving. "
    "Geen verbinding met productiedata."
)

token = authenticate_owner()

try:

    principal = require_principal()

    st.success(
        "PASS — Authenticated and authorized owner"
    )

    st.write(
        "Google-identiteit geverifieerd."
    )

    st.write(
        "Gebruiker staat op de allowlist."
    )

    st.info(
        "Geen productiedata geladen. "
        "Geen opslagwijzigingen mogelijk."
    )

    if st.button("Uitloggen"):
        st.logout()

finally:

    reset_authenticated_session(token)
