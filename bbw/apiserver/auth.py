"""Sign in with Apple, plus a development sign-in that only exists when explicitly switched on.

The app sends the identity token Apple gives it; we check Apple's signature, issuer, audience
(our bundle id) and expiry, then issue our own session token (the app keeps it in the Keychain).
We store Apple's stable user id (`sub`) and nothing else from the token: no email.
"""
from __future__ import annotations

import os

APPLE_ISSUER = "https://appleid.apple.com"
APPLE_KEYS = "https://appleid.apple.com/auth/keys"


class AuthError(Exception):
    pass


_jwks = None


def _apple_key(token: str):
    global _jwks
    import jwt
    if _jwks is None:
        _jwks = jwt.PyJWKClient(APPLE_KEYS, cache_keys=True)
    return _jwks.get_signing_key_from_jwt(token).key


# Tests swap this for a local key.
key_for_token = _apple_key


def verify_apple(identity_token: str) -> str:
    """Return Apple's stable user id for a valid identity token."""
    import jwt
    audience = os.environ.get("BBW_APPLE_CLIENT_ID")
    if not audience:
        raise AuthError("Sign in with Apple is not configured on this server (BBW_APPLE_CLIENT_ID)")
    try:
        claims = jwt.decode(identity_token, key_for_token(identity_token), algorithms=["RS256"],
                            audience=audience, issuer=APPLE_ISSUER, options={"require": ["sub", "exp", "iat"]})
    except Exception as e:  # noqa: BLE001  (any failure is a refused sign-in)
        raise AuthError(f"identity token refused: {type(e).__name__}") from None
    return claims["sub"]


def dev_auth_enabled() -> bool:
    on = os.environ.get("BBW_DEV_AUTH") == "1"
    if on and os.environ.get("BBW_ENV") == "production":
        raise RuntimeError("BBW_DEV_AUTH must not be on in production")
    return on
