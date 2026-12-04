"""Configuration and request identity for the shared Altero server."""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from urllib.parse import urlsplit

MODE_ENV = "ZOTERO_MCP_MULTI_USER"
SINGLE_USER_TAG = "zotero-mcp-single-user"
ALTERO_SUBJECT = "altero-api-key"

# Only tools whose library operations use the request-scoped Web API client.
# New tools require review before they are available on a shared server.
MULTI_USER_TOOLS = frozenset({
    "search",
    "fetch",
    "zotero_add_item",
    "zotero_advanced_search",
    "zotero_batch_update",
    "zotero_delete_item",
    "zotero_get_collection_items",
    "zotero_get_collections",
    "zotero_get_item_children",
    "zotero_get_item_fulltext",
    "zotero_get_item_metadata",
    "zotero_get_item_related",
    "zotero_get_notes",
    "zotero_get_recent",
    "zotero_get_tags",
    "zotero_list_libraries",
    "zotero_manage_collection",
    "zotero_manage_note",
    "zotero_search_by_citation_key",
    "zotero_search_by_tag",
    "zotero_search_collections",
    "zotero_search_items",
    "zotero_set_item_collections",
    "zotero_update_item",
})


# The standard connector's search/fetch contract has fixed argument names.
GROUP_SCOPED_TOOLS = MULTI_USER_TOOLS - {"zotero_list_libraries", "search", "fetch"}

_group_id: ContextVar[int | None] = ContextVar("altero_group_id", default=None)


def active_group_id() -> int | None:
    return _group_id.get()


@contextmanager
def group_scope(group_id: int | None):
    token = _group_id.set(group_id)
    try:
        yield
    finally:
        _group_id.reset(token)


def enabled() -> bool:
    return os.getenv(MODE_ENV, "").strip().lower() in {"true", "yes", "1"}


def api_url() -> str:
    """Require an explicit, operator-controlled Altero API origin."""
    value = os.getenv("ZOTERO_API_URL", "").strip().rstrip("/")
    try:
        url = urlsplit(value)
        if (
            url.scheme in {"http", "https"} and url.hostname
            and url.username is None and url.password is None
            and not url.query and not url.fragment
            and (url.port is None or 0 < url.port <= 65535)
        ):
            return value
    except ValueError:
        pass
    raise ValueError(f"{MODE_ENV} requires ZOTERO_API_URL to be an explicit HTTP(S) API base URL.")


def request_identity():
    from fastmcp.server.dependencies import get_access_token

    identity = get_access_token()
    if identity is None or identity.subject != f"{ALTERO_SUBJECT}:{identity.client_id}":
        raise ValueError("This request requires a verified Altero API key.")
    return identity
