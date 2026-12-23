"""raise_on_error=True re-raises the original model exception after the errored run is recorded."""

from typing import Any, AsyncIterator, Iterator

import pytest

from agno.agent import Agent
from agno.exceptions import ModelRateLimitError
from agno.models.base import Model
from agno.models.response import ModelResponse
from agno.run.agent import RunErrorEvent, RunOutput
from agno.run.base import RunStatus


class RateLimitedModel(Model):
    def __init__(self) -> None:
        super().__init__(id="mock-429", name="mock-429", provider="test")

    def __deepcopy__(self, memo: dict) -> "RateLimitedModel":
        return type(self)()

    def invoke(self, *args: Any, **kwargs: Any) -> ModelResponse:
        raise ModelRateLimitError(message="Rate limit exceeded", status_code=429)

    async def ainvoke(self, *args: Any, **kwargs: Any) -> ModelResponse:
        raise ModelRateLimitError(message="Rate limit exceeded", status_code=429)

    def invoke_stream(self, *args: Any, **kwargs: Any) -> Iterator[ModelResponse]:
        raise ModelRateLimitError(message="Rate limit exceeded", status_code=429)
        yield  # pragma: no cover

    async def ainvoke_stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ModelResponse]:
        raise ModelRateLimitError(message="Rate limit exceeded", status_code=429)
        yield  # pragma: no cover

    def _parse_provider_response(self, response: Any, **kwargs: Any) -> ModelResponse:
        return response

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response


def test_run_raise_on_error_propagates_original_exception_after_retries():
    agent = Agent(
        model=RateLimitedModel(),
        telemetry=False,
        raise_on_error=True,
        retries=1,
        delay_between_retries=0,
    )
    with pytest.raises(ModelRateLimitError):
        agent.run("hello")


def test_run_default_returns_error_status():
    agent = Agent(model=RateLimitedModel(), telemetry=False)
    response = agent.run("hello")
    assert response.status == RunStatus.error


async def test_arun_raise_on_error_propagates_original_exception():
    agent = Agent(model=RateLimitedModel(), telemetry=False, raise_on_error=True)
    with pytest.raises(ModelRateLimitError):
        await agent.arun("hello")


def test_sync_stream_raise_on_error_yields_error_event_then_raises():
    agent = Agent(model=RateLimitedModel(), telemetry=False, raise_on_error=True)
    events = []
    with pytest.raises(ModelRateLimitError):
        for event in agent.run("hello", stream=True, stream_events=True):
            events.append(event)
    assert any(isinstance(event, RunErrorEvent) for event in events)


async def test_async_stream_raise_on_error_yields_error_event_then_raises():
    agent = Agent(model=RateLimitedModel(), telemetry=False, raise_on_error=True)
    events = []
    with pytest.raises(ModelRateLimitError):
        async for event in agent.arun("hello", stream=True, stream_events=True):
            events.append(event)
    assert any(isinstance(event, RunErrorEvent) for event in events)


def test_continue_run_raise_on_error_propagates_original_exception():
    agent = Agent(model=RateLimitedModel(), telemetry=False, raise_on_error=True)
    run_response = RunOutput(run_id="run-continue", session_id="session-continue", status=RunStatus.error)
    with pytest.raises(ModelRateLimitError):
        agent.continue_run(run_response=run_response)


async def test_acontinue_run_raise_on_error_propagates_original_exception():
    agent = Agent(model=RateLimitedModel(), telemetry=False, raise_on_error=True)
    run_response = RunOutput(run_id="run-acontinue", session_id="session-acontinue", status=RunStatus.error)
    with pytest.raises(ModelRateLimitError):
        await agent.acontinue_run(run_response=run_response)


def test_continue_run_stream_raise_on_error_yields_error_event_then_raises():
    agent = Agent(model=RateLimitedModel(), telemetry=False, raise_on_error=True)
    run_response = RunOutput(run_id="run-continue-stream", session_id="session-continue-stream", status=RunStatus.error)
    events = []
    with pytest.raises(ModelRateLimitError):
        for event in agent.continue_run(run_response=run_response, stream=True, stream_events=True):
            events.append(event)
    assert any(isinstance(event, RunErrorEvent) for event in events)


async def test_acontinue_run_stream_raise_on_error_yields_error_event_then_raises():
    agent = Agent(model=RateLimitedModel(), telemetry=False, raise_on_error=True)
    run_response = RunOutput(
        run_id="run-acontinue-stream", session_id="session-acontinue-stream", status=RunStatus.error
    )
    events = []
    with pytest.raises(ModelRateLimitError):
        async for event in agent.acontinue_run(run_response=run_response, stream=True, stream_events=True):
            events.append(event)
    assert any(isinstance(event, RunErrorEvent) for event in events)
