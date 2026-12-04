"""Exercise Altero per-user authentication through the real HTTP MCP endpoint."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest
from starlette.testclient import TestClient

from zotero_mcp import _http_auth, _multi_user, client
from zotero_mcp.server import mcp

ALTERO_URL = "https://altero.test"
KEYS = {"alice-key": "11", "bob-key": "42"}
ITEM_KEY = "ABCD2345"
HEADERS = {"Accept": "application/json, text/event-stream"}


@pytest.fixture
def mode(monkeypatch):
    monkeypatch.setenv(_multi_user.MODE_ENV, "true")
    monkeypatch.setenv("ZOTERO_API_URL", ALTERO_URL)
    monkeypatch.setenv("ZOTERO_LOCAL", "false")
    monkeypatch.setenv("ZOTERO_MCP_SCHEMA_REFRESH", "0")
    monkeypatch.delenv("ZOTERO_MCP_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("ZOTERO_API_KEY", raising=False)
    # Leftover library settings from a single-user install must not be used.
    monkeypatch.setenv("ZOTERO_LIBRARY_ID", "999")
    monkeypatch.setenv("ZOTERO_LIBRARY_TYPE", "group")


@pytest.mark.parametrize(
    ("setting", "value", "match"),
    [
        ("ZOTERO_MCP_AUTH_TOKEN", "old-shared-key", "requires removing"),
        ("ZOTERO_API_KEY", "old-upstream-key", "requires removing"),
        ("ZOTERO_LOCAL", "true", "requires web API mode"),
        ("ZOTERO_API_URL", "", "explicit HTTP"),
        ("ZOTERO_API_URL", "https://user:secret@altero.test", "explicit HTTP"),
    ],
)
def test_multi_user_requires_explicit_web_only_configuration(mode, monkeypatch, setting, value, match):
    monkeypatch.setenv(setting, value)
    with pytest.raises(ValueError, match=match):
        _http_auth.configure_http_auth(SimpleNamespace(auth=None), "0.0.0.0")


def test_client_needs_current_request_identity(mode, monkeypatch):
    monkeypatch.setenv("ZOTERO_API_KEY", "stale-process-key")
    with pytest.raises(ValueError, match="verified Altero API key"):
        client.get_zotero_client()


def test_two_altero_users_share_mcp_with_separate_credentials(mode, monkeypatch, tmp_path):
    keys = KEYS.copy()
    writes = []

    def resolve_key(request):
        assert str(request.url) == f"{ALTERO_URL}/keys/current"
        user_id = keys.get(request.headers["Zotero-API-Key"])
        if user_id is None:
            return httpx.Response(403)
        return httpx.Response(200, json={"userID": int(user_id)})

    auth_transport = httpx.MockTransport(resolve_key)
    monkeypatch.setattr(_http_auth, "httpx", SimpleNamespace(
        AsyncClient=lambda **kwargs: httpx.AsyncClient(transport=auth_transport, **kwargs),
        HTTPError=httpx.HTTPError,
    ))

    upstream_http = client._pyzotero_httpx()
    zotero_factory = client.zotero.Zotero

    def altero(request):
        token = request.headers.get("Authorization", "").removeprefix("Bearer ")
        user_id = keys[token]
        assert request.url.host == "altero.test"
        if request.url.path == "/itemTypeFields":
            return upstream_http.Response(200, json=[{"field": "title"}])
        if request.url.path == "/items/new":
            return upstream_http.Response(200, json={"itemType": "journalArticle", "title": ""})
        assert request.url.path.startswith(f"/users/{user_id}/")
        if request.method == "POST":
            writes.append((user_id, request.url.path, request.content))
            return upstream_http.Response(200, json={
                "success": {"0": "NEWC2345"}, "successful": {"0": {"key": "NEWC2345"}},
            })
        item = {"key": ITEM_KEY, "version": 1, "data": {
            "key": ITEM_KEY, "version": 1, "itemType": "journalArticle",
            "title": f"Private title for {user_id}",
        }}
        if request.url.path.endswith(f"/items/{ITEM_KEY}"):
            return upstream_http.Response(200, json=item)
        return upstream_http.Response(200, json=[])

    def create_mock_zotero(**kwargs):
        upstream = upstream_http.Client(transport=upstream_http.MockTransport(altero))
        return zotero_factory(client=upstream, **kwargs)

    monkeypatch.setattr(client.zotero, "Zotero", create_mock_zotero)
    monkeypatch.setattr(mcp, "auth", None)
    monkeypatch.setattr(mcp, "_transforms", list(mcp._transforms))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    config_dir = tmp_path / ".config" / "zotero-mcp"
    config_dir.mkdir(parents=True)
    (config_dir / "config.json").write_text("{}")

    def forbid_semantic_search(*args, **kwargs):
        pytest.fail("A shared server must never query the local semantic index")

    monkeypatch.setattr(
        "zotero_mcp.semantic_search.create_semantic_search", forbid_semantic_search,
    )
    _http_auth.configure_http_auth(mcp, "0.0.0.0")
    mcp.disable(tags={_multi_user.SINGLE_USER_TAG})

    def rpc(test_client, token, method, params=None):
        headers = {**HEADERS, "Mcp-Protocol-Version": "2025-06-18"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        message = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
        return test_client.post("/mcp", headers=headers, json=message)

    def call(test_client, token, name, arguments=None):
        return rpc(test_client, token, "tools/call",
                   {"name": name, "arguments": arguments or {}})

    app = mcp.http_app(path="/mcp", stateless_http=True, json_response=True)
    with TestClient(app) as test_client:
        for key in (None, "invalid-key"):
            response = rpc(test_client, key, "tools/list")
            assert response.status_code == 401

        listed = rpc(test_client, "alice-key", "tools/list").json()["result"]["tools"]
        names = {tool["name"] for tool in listed}
        assert {"zotero_search_items", "zotero_manage_collection"} <= names
        assert not names - _multi_user.MULTI_USER_TOOLS
        denied = call(test_client, "alice-key", "zotero_attach_file")
        assert denied.json().get("error") or denied.json()["result"]["isError"]

        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(
                lambda key: call(test_client, key, "zotero_get_item_metadata", {"item_key": ITEM_KEY}),
                keys,
            ))
        assert "Private title for 11" in responses[0].text
        assert "Private title for 42" in responses[1].text
        assert "Private title for 42" not in responses[0].text
        assert "Private title for 11" not in responses[1].text
        assert all(key not in response.text for response in responses for key in keys)
        resource = rpc(test_client, "bob-key", "resources/read", {"uri": f"zotero://items/{ITEM_KEY}"})
        assert "Private title for 42" in resource.text

        for key in keys:
            response = call(test_client, key, "zotero_manage_collection",
                            {"action": "create", "name": f"Collection {keys[key]}"})
            assert "NEWC2345" in response.text, response.text
        assert [(user_id, path) for user_id, path, _ in writes] == [
            ("11", "/users/11/collections"), ("42", "/users/42/collections"),
        ]

        inline = call(test_client, "bob-key", "zotero_add_item", {
            "source": '{"type":"article-journal","title":"Bob new article"}',
            "source_type": "csl_json",
        })
        assert "NEWC2345" in inline.text, inline.text
        assert writes[-1][:2] == ("42", "/users/42/items")
        assert b"Bob new article" in writes[-1][2]
        local_file = call(test_client, "bob-key", "zotero_add_item", {
            "source": "/tmp/private.bib", "source_type": "bibtex",
        })
        assert "accepts inline BibTeX or CSL JSON" in local_file.text
        assert len(writes) == 3

        empty = call(test_client, "alice-key", "zotero_search_items", {"query": "missing paper"})
        assert "No items found" in empty.text, empty.text
        del keys["alice-key"]
        assert rpc(test_client, "alice-key", "tools/list").status_code == 401
        assert rpc(test_client, "bob-key", "tools/list").status_code == 200
