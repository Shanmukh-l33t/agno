"""A member with history must receive list-of-blocks input verbatim.

With ``determine_input_for_members=False`` the team hands the user input to the
member directly. When the member has ``add_history_to_context=True`` the team
appends that input to the member's history as a user message; a content-block
list used to be dropped, leaving the member with only its prior conversation.
"""

from typing import Any, List

import pytest

from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.metrics import MessageMetrics
from agno.models.base import Model
from agno.models.response import ModelResponse
from agno.team import Team

BLOCKS = [{"type": "text", "text": "Which river flows through it?"}]


class _LocalModel(Model):
    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.calls: List[List[Any]] = []
        self.delegations = 0

    def invoke(self, messages, **kwargs):
        if self.id == "leader":
            self.delegations += 1
            call = {
                "id": f"delegate-{self.delegations}",
                "type": "function",
                "function": {
                    "name": "delegate_task_to_member",
                    "arguments": '{"member_id":"worker","task":"answer"}',
                },
            }
            return ModelResponse(role="assistant", tool_calls=[call], response_usage=MessageMetrics())
        self.calls.append([(m.role, m.content) for m in messages if m.role != "system"])
        return ModelResponse(role="assistant", content="Paris.", response_usage=MessageMetrics())

    def _parse_provider_response(self, response, **kwargs):
        return response

    async def ainvoke(self, *args, **kwargs):
        return self.invoke(*args, **kwargs)

    def invoke_stream(self, *args, **kwargs):
        yield self.invoke(*args, **kwargs)

    async def ainvoke_stream(self, *args, **kwargs):
        yield self.invoke(*args, **kwargs)

    def _parse_provider_response_delta(self, response):
        return response


def _team(worker_model: _LocalModel) -> Team:
    worker = Agent(
        id="worker",
        name="Worker",
        model=worker_model,
        add_history_to_context=True,
        telemetry=False,
    )
    return Team(
        model=_LocalModel(id="leader", provider="local"),
        members=[worker],
        determine_input_for_members=False,
        respond_directly=True,
        db=InMemoryDb(),
        telemetry=False,
    )


def test_member_history_keeps_content_block_input():
    worker_model = _LocalModel(id="worker", provider="local")
    team = _team(worker_model)

    team.run("Name the capital of France.", session_id="demo")
    team.run(BLOCKS, session_id="demo")

    assert worker_model.calls[-1] == [
        ("user", "Name the capital of France."),
        ("assistant", "Paris."),
        ("user", BLOCKS),
    ]


@pytest.mark.asyncio
async def test_member_history_keeps_content_block_input_async():
    worker_model = _LocalModel(id="worker", provider="local")
    team = _team(worker_model)

    await team.arun("Name the capital of France.", session_id="demo")
    await team.arun(BLOCKS, session_id="demo")

    assert worker_model.calls[-1] == [
        ("user", "Name the capital of France."),
        ("assistant", "Paris."),
        ("user", BLOCKS),
    ]
