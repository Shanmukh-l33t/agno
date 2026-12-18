"""An OpenAI-compatible error with the message at the top level keeps its message."""

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI

from agno.exceptions import ContextWindowExceededError, ModelProviderError
from agno.models.message import Message
from agno.models.openai.chat import OpenAIChat
from agno.models.openai.responses import OpenAIResponses

FLAT = {"object": "error", "message": "maximum context length exceeded", "type": "BadRequestError", "code": 400}
NESTED = {"error": {"message": "maximum context length exceeded", "type": "BadRequestError", "code": 400}}


def _transport(payload):
    def handle(request):
        return httpx.Response(400, json=payload, headers={"content-type": "application/json"})

    return httpx.MockTransport(handle)


@pytest.mark.parametrize("model_class", [OpenAIChat, OpenAIResponses])
@pytest.mark.parametrize("payload", [FLAT, NESTED])
@pytest.mark.parametrize("use_async", [False, True])
async def test_provider_message_survives(model_class, payload, use_async):
    transport = _transport(payload)
    messages = [Message(role="user", content="Hello")]
    with OpenAI(api_key="test", http_client=httpx.Client(transport=transport)) as client:
        async with AsyncOpenAI(api_key="test", http_client=httpx.AsyncClient(transport=transport)) as async_client:
            model = model_class(id="test-model", client=client, async_client=async_client)

            # A context length error is raised as ContextWindowExceededError by the adapter; any
            # ModelProviderError carrying the provider's own message proves the payload was read.
            with pytest.raises(ModelProviderError) as exc_info:
                if use_async:
                    await model.ainvoke(messages, Message(role="assistant"))
                else:
                    model.invoke(messages, Message(role="assistant"))

    assert "maximum context length exceeded" in str(exc_info.value)
    assert exc_info.value.status_code == 400


def test_flat_context_error_classifies_as_context_window_exceeded():
    payload = dict(FLAT, code="context_length_exceeded")
    transport = _transport(payload)
    model = OpenAIChat(id="test-model", client=OpenAI(api_key="test", http_client=httpx.Client(transport=transport)))

    with pytest.raises(ContextWindowExceededError, match="maximum context length exceeded"):
        model.invoke([Message(role="user", content="Hello")], Message(role="assistant"))


def test_non_json_body_falls_back_to_response_text():
    def handle(request):
        return httpx.Response(400, text="bad gateway from proxy", headers={"content-type": "text/plain"})

    model = OpenAIChat(
        id="test-model", client=OpenAI(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handle)))
    )
    with pytest.raises(ModelProviderError, match="bad gateway from proxy"):
        model.invoke([Message(role="user", content="Hello")], Message(role="assistant"))
