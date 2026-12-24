"""Offline checks for the Gainflow authenticated MCP cookbook example."""

import asyncio
import importlib.util
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from mcp.types import ListToolsResult, Tool

from agno.tools.mcp import MCPTools

EXAMPLE = Path(__file__).resolve().parents[5] / "cookbook/91_tools/mcp/gainflow.py"


def load_example():
    spec = importlib.util.spec_from_file_location("gainflow_cookbook", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_builds_bearer_params_without_network():
    example = load_example()

    params = example.build_server_params("test-key")

    assert params.url == "https://mcp.gainflow.ai/mcp"
    assert params.headers == {"Authorization": "Bearer test-key"}


@pytest.mark.asyncio
async def test_include_tools_keeps_only_scrape_url():
    session = AsyncMock()
    session.list_tools.return_value = ListToolsResult(
        tools=[
            Tool(name="scrape_url", description="", input_schema={"type": "object", "properties": {}}),
            Tool(name="list_plans", description="", input_schema={"type": "object", "properties": {}}),
        ]
    )
    toolkit = MCPTools(session=session, include_tools=["scrape_url"])

    await toolkit.build_tools()

    assert list(toolkit.get_functions()) == ["scrape_url"]


def test_run_agent_passes_filter_and_checks_names(monkeypatch, capsys):
    example = load_example()
    created = {}
    monkeypatch.setenv("GAINFLOW_API_KEY", "test-key")

    class FakeTools:
        def __init__(self, **kwargs):
            created["tools"] = kwargs
            self.functions = {"scrape_url": object()}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def get_functions(self):
            return self.functions

    class FakeAgent:
        def __init__(self, **kwargs):
            created["agent"] = kwargs

        async def aprint_response(self, *args, **kwargs):
            created["called"] = True

    monkeypatch.setattr(example, "MCPTools", FakeTools)
    monkeypatch.setattr(example, "Agent", FakeAgent)

    asyncio.run(example.run_agent(example.GAINFLOW_PRICING_URL))

    assert created["tools"]["transport"] == "streamable-http"
    assert created["tools"]["include_tools"] == ["scrape_url"]
    assert created["tools"]["server_params"].headers == {"Authorization": "Bearer test-key"}
    assert "Registered tools: ['scrape_url']" in capsys.readouterr().out
    assert created["called"] is True


def test_run_agent_stops_when_unexpected_tools_are_registered(monkeypatch, capsys):
    example = load_example()
    messages = []
    monkeypatch.setenv("GAINFLOW_API_KEY", "test-key")

    class FakeTools:
        def __init__(self, **kwargs):
            self.functions = {"scrape_url": object(), "list_plans": object()}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def get_functions(self):
            return self.functions

    class ForbiddenAgent:
        def __init__(self, **kwargs):
            raise AssertionError("Agent must not be created with unexpected tools")

    monkeypatch.setattr(example, "MCPTools", FakeTools)
    monkeypatch.setattr(example, "Agent", ForbiddenAgent)
    monkeypatch.setattr(example, "log_error", lambda message, **kwargs: messages.append(message))

    asyncio.run(example.run_agent(example.GAINFLOW_PRICING_URL))

    assert "Registered tools: ['list_plans', 'scrape_url']" in capsys.readouterr().out
    assert messages == ["Expected only scrape_url, got ['list_plans', 'scrape_url']. Check the key's scopes."]


def test_run_agent_requires_api_key(monkeypatch):
    example = load_example()
    messages = []
    monkeypatch.delenv("GAINFLOW_API_KEY", raising=False)
    monkeypatch.setattr(example, "log_error", lambda message, **kwargs: messages.append(message))

    asyncio.run(example.run_agent(example.GAINFLOW_PRICING_URL))

    assert messages == ["GAINFLOW_API_KEY environment variable not set."]
