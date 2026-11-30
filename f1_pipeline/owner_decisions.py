from datetime import datetime, timezone
import contextvars

_PRINCIPAL = contextvars.ContextVar(
    "f1_owner_principal",
    default=None,
)

def require(condition, message):

    if not condition:
        raise ValueError(message)

def authorized_identity(
    claims,
    allowed_emails,
):

    require(
        isinstance(claims, dict),

        "Authenticated identity required"
    )

    require(
        claims.get("is_logged_in") is True,

        "User not authenticated"
    )

    require(
        claims.get("email_verified") is True,

        "Verified email required"
    )

    email = str(
        claims.get("email", "")
    ).strip().casefold()

    subject = str(
        claims.get("sub", "")
    ).strip()

    issuer = str(
        claims.get("iss", "")
    ).strip()

    require(
        issuer in {
            "https://accounts.google.com",
            "accounts.google.com",
        },

        "Untrusted identity provider"
    )

    require(
        bool(subject),

        "Authenticated subject missing"
    )

    permitted = {
        str(value).strip().casefold()

        for value in allowed_emails

        if str(value).strip()
    }

    require(
        email in permitted,

        "User not authorized"
    )

    expiry = float(
        claims.get("exp", 0)
    )

    now = datetime.now(
        timezone.utc
    ).timestamp()

    require(
        expiry > now,

        "Authentication expired"
    )

    return {
        "subject": subject,

        "email": email,

        "issuer": issuer,
    }

def bind_authenticated_session(
    claims,
    allowed_emails,
):

    principal = authorized_identity(
        claims,
        allowed_emails,
    )

    return _PRINCIPAL.set(
        principal
    )

def reset_authenticated_session(token):

    _PRINCIPAL.reset(token)

def require_principal():

    principal = _PRINCIPAL.get()

    require(
        principal is not None,

        "Authenticated owner session required"
    )

    return dict(principal)
