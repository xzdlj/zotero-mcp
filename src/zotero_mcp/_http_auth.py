"""Shared-secret authentication and bind safeguards for HTTP transports."""

import hashlib
import hmac
import ipaddress
import os
import re
import sys

import httpx
from fastmcp.server.auth import AccessToken, TokenVerifier

from zotero_mcp import _multi_user
from zotero_mcp.utils import is_local_mode

_TOKEN_ENV = "ZOTERO_MCP_AUTH_TOKEN"
_BEARER_PATTERN = re.compile(r"[A-Za-z0-9._~+/-]+=*")


def validate_auth_token(value: object) -> str:
    """Reject malformed secrets without including their contents in errors."""
    # RFC 6750 bearer credentials. Do not trim or coerce configured secrets:
    # a JSON null/number or an accidental newline must not become a credential.
    if not isinstance(value, str) or not _BEARER_PATTERN.fullmatch(value):
        raise ValueError(
            f"{_TOKEN_ENV} must be a non-empty bearer token string with no whitespace. "
            "Remove the setting to disable shared-secret authentication."
        )
    return value


class _SharedSecretVerifier(TokenVerifier):
    """Verify a single configured secret without retaining its plaintext."""

    def __init__(self, token: str):
        super().__init__(required_scopes=[])
        self._token_digest = hashlib.sha256(token.encode("utf-8")).digest()

    async def verify_token(self, token: str) -> AccessToken | None:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        if not hmac.compare_digest(digest, self._token_digest):
            return None
        return AccessToken(token=token, client_id="zotero-mcp", scopes=[])


class _AlteroKeyVerifier(TokenVerifier):
    """Ask Altero to identify the owner of the API key on each request."""

    def __init__(self, endpoint: str):
        super().__init__(required_scopes=[])
        self._key_url = f"{endpoint}/keys/current"

    async def verify_token(self, token: str) -> AccessToken | None:
        if not _BEARER_PATTERN.fullmatch(token):
            return None
        try:
            async with httpx.AsyncClient(
                follow_redirects=False, timeout=5.0, trust_env=False,
            ) as client:
                response = await client.get(self._key_url, headers={
                    "Zotero-API-Key": token,
                    "Zotero-API-Version": "3",
                })
            if response.status_code != 200:
                return None
            user_id = str(response.json()["userID"])
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            return None
        if not re.fullmatch(r"[1-9][0-9]*", user_id):
            return None
        return AccessToken(
            token=token, client_id=user_id, scopes=[],
            subject=f"{_multi_user.ALTERO_SUBJECT}:{user_id}",
        )


def _is_loopback_host(host: str) -> bool:
    """Recognize explicit loopback addresses without trusting DNS aliases."""
    if host.lower().removesuffix(".") == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.removeprefix("[").removesuffix("]")).is_loopback
    except ValueError:
        return False


def configure_http_auth(mcp, host: str, allow_unauthenticated: bool = False) -> None:
    """Configure authentication before FastMCP constructs either HTTP app."""
    token = os.environ.get(_TOKEN_ENV)
    if _multi_user.enabled():
        if token is not None or os.getenv("ZOTERO_API_KEY"):
            raise ValueError(
                f"{_multi_user.MODE_ENV} requires removing {_TOKEN_ENV} and ZOTERO_API_KEY."
            )
        if is_local_mode():
            raise ValueError(f"{_multi_user.MODE_ENV} requires web API mode (ZOTERO_LOCAL=false).")
        mcp.auth = _AlteroKeyVerifier(_multi_user.api_url())
        return
    if token is not None:
        mcp.auth = _SharedSecretVerifier(validate_auth_token(token))

    # Preserve an auth provider configured by FastMCP itself when no shared
    # secret is supplied. The escape hatch never disables configured auth.
    if mcp.auth is not None:
        return
    if not _is_loopback_host(host) and not allow_unauthenticated:
        raise ValueError(
            "Refusing to serve unauthenticated HTTP on a non-loopback host. "
            f"Set {_TOKEN_ENV} (generate one with: python -c "
            "'import secrets; print(secrets.token_urlsafe(32))'), "
            "use --host 127.0.0.1, or explicitly opt in with --allow-unauthenticated."
        )
    print(
        "Warning: HTTP authentication is disabled. Anyone who can reach this "
        "listener, including through a tunnel, can use its enabled tools. "
        f"Set {_TOKEN_ENV} to require a bearer token.",
        file=sys.stderr,
    )
