"""Unit tests for the SerpentTools toolkit.

The serpent-api SDK is stubbed before importing the toolkit so these tests run
offline without the package installed or any network access.
"""

import json
import sys
import types
from unittest.mock import MagicMock, patch

import pytest

_fake_serpent_api = types.ModuleType("serpent_api")


class _SerpentAPIError(Exception):
    pass


_fake_serpent_api.SerpentAPI = MagicMock()
_fake_serpent_api.SerpentAPIError = _SerpentAPIError

with patch.dict(sys.modules, {"serpent_api": _fake_serpent_api}):
    from agno.tools import serpent as serpent_module
    from agno.tools.serpent import SerpentTools


@pytest.fixture(autouse=True)
def clear_env(monkeypatch):
    monkeypatch.delenv("SERPENT_API_KEY", raising=False)


@pytest.fixture
def mock_client():
    with patch.object(serpent_module, "SerpentAPI") as mock_cls:
        client = MagicMock()
        mock_cls.return_value = client
        yield client, mock_cls


def make_tools(**overrides):
    return SerpentTools(api_key="test_key", **overrides)


# Initialization tests


def test_init_without_api_key_raises():
    with pytest.raises(ValueError, match="SERPENT_API_KEY not set"):
        SerpentTools()


def test_init_with_env_var(monkeypatch, mock_client):
    client, mock_cls = mock_client
    monkeypatch.setenv("SERPENT_API_KEY", "env_key")
    tools = SerpentTools()
    assert tools.api_key == "env_key"
    mock_cls.assert_called_once_with(api_key="env_key")


def test_init_with_explicit_api_key(mock_client):
    client, mock_cls = mock_client
    tools = make_tools()
    assert tools.api_key == "test_key"
    mock_cls.assert_called_once_with(api_key="test_key")


def test_web_search_registered_by_default(mock_client):
    tools = make_tools()
    assert "web_search" in tools.functions


def test_web_search_registration_flag(mock_client):
    tools = make_tools(enable_web_search=False)
    assert "web_search" not in tools.functions


def test_all_registers_web_search(mock_client):
    tools = make_tools(enable_web_search=False, all=True)
    assert "web_search" in tools.functions


# Search tests


def test_web_search_returns_bounded_title_link_snippet(mock_client):
    client, _ = mock_client
    client.quick_search.return_value = {
        "results": {
            "organic": [
                {"title": "One", "url": "https://one.example", "snippet": "First"},
                {"title": "Two", "url": "https://two.example", "snippet": "Second"},
                {"title": "Three", "url": "https://three.example", "snippet": "Third"},
            ]
        }
    }
    tools = make_tools()

    result = tools.web_search("agent tools", country="gb", max_results=2)

    client.quick_search.assert_called_once_with("agent tools", country="gb", num=2)
    assert json.loads(result) == [
        {"title": "One", "link": "https://one.example", "snippet": "First"},
        {"title": "Two", "link": "https://two.example", "snippet": "Second"},
    ]


def test_web_search_handles_incomplete_results(mock_client):
    client, _ = mock_client
    client.quick_search.return_value = {
        "results": {
            "organic": [
                {"url": "https://no-title.example"},
                {"title": "Title only"},
                {"snippet": "Snippet only"},
            ]
        }
    }
    tools = make_tools()

    result = tools.web_search("partial", max_results=5)

    assert json.loads(result) == [
        {"title": "", "link": "https://no-title.example", "snippet": ""},
        {"title": "Title only", "link": "", "snippet": ""},
        {"title": "", "link": "", "snippet": "Snippet only"},
    ]


def test_web_search_empty_results_is_empty_list(mock_client):
    client, _ = mock_client
    client.quick_search.return_value = {"results": {"organic": []}}
    tools = make_tools()

    result = tools.web_search("nothing")

    assert json.loads(result) == []
    assert "error" not in json.loads(result)


def test_web_search_missing_results_key_is_empty_list(mock_client):
    client, _ = mock_client
    client.quick_search.return_value = {}
    tools = make_tools()

    assert json.loads(tools.web_search("nothing")) == []


def test_web_search_request_error_is_error_object(mock_client):
    client, _ = mock_client
    client.quick_search.side_effect = _SerpentAPIError("Invalid API key")
    tools = make_tools()

    result = tools.web_search("anything")

    assert json.loads(result) == {"error": "Invalid API key"}


def test_web_search_empty_query_returns_error(mock_client):
    client, _ = mock_client
    tools = make_tools()

    result = tools.web_search("   ")

    assert json.loads(result) == {"error": "Please provide a query to search for"}
    client.quick_search.assert_not_called()


def test_web_search_non_positive_limit_returns_error(mock_client):
    client, _ = mock_client
    tools = make_tools()

    result = tools.web_search("query", max_results=0)

    assert json.loads(result) == {"error": "max_results must be at least 1"}
    client.quick_search.assert_not_called()


def test_web_search_rejects_max_results_above_100(mock_client):
    client, _ = mock_client
    tools = make_tools()

    result = tools.web_search("query", max_results=101)

    assert json.loads(result) == {"error": "max_results must be at most 100"}
    client.quick_search.assert_not_called()
