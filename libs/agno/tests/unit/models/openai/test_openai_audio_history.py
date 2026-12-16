import base64
import json
import time

import httpx2
import pytest
from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.models.openai import OpenAIChat


@pytest.mark.parametrize("mode", ["single", "repeat", "split", "expiry", "both"])
def test_audio_history(monkeypatch, mode):
    audio_id = "audio_fixed_789"
    expires = int(time.time()) + 3600
    pcm = b"\x01\x00\x03\x00" * 240
    parts = [pcm] if mode in ("single", "expiry") else [pcm[:240], pcm[240:480], pcm[480:]]
    audio = [{"transcript": "Hello"}]

    for i, part in enumerate(parts):
        item = {"data": base64.b64encode(part).decode()}
        if i == 0:
            item["id"] = audio_id
        audio.append(item)

    if mode in ("repeat", "expiry", "both"):
        audio.append({"expires_at": expires})

    if mode == "repeat":
        for item in audio:
            item["id"] = audio_id

    requests = []

    def send(self, request, **kwargs):
        body = json.loads(request.content)
        assert request.url.path.endswith("/chat/completions")
        assert body["stream"]
        requests.append(body["messages"])

        deltas = [{"audio": a} for a in audio] if len(requests) == 1 else [{"content": "OK"}]
        deltas[1 if len(requests) == 1 else 0]["role"] = "assistant"

        lines = []
        for delta in deltas + [{}]:
            chunk = dict(
                id=f"chatcmpl_{len(requests)}",
                object="chat.completion.chunk",
                created=int(time.time()),
                model="gpt-audio",
                choices=[
                    dict(
                        index=0,
                        delta=delta,
                        finish_reason=None if delta else "stop",
                    )
                ],
            )
            lines.append("data: " + json.dumps(chunk) + "\n\n")

        return httpx2.Response(
            200,
            request=request,
            headers={"content-type": "text/event-stream"},
            text="".join(lines) + "data: [DONE]\n\n",
        )

    monkeypatch.setattr(httpx2.Client, "send", send)

    agent = Agent(
        model=OpenAIChat(
            id="gpt-audio",
            api_key="offline",
            modalities=["text", "audio"],
            audio={"voice": "alloy", "format": "pcm16"},
        ),
        add_history_to_context=True,
        db=InMemoryDb(),
        num_history_runs=3,
        telemetry=False,
    )

    events = list(agent.run("Say hello", session_id="demo", stream=True))

    saved = agent.get_last_run_output(session_id="demo").response_audio

    list(agent.run("Continue", session_id="demo", stream=True))

    assert len(requests) == 2

    chunks = [e.response_audio for e in events if getattr(e, "response_audio", None)]

    # Verify that all original audio samples were received.
    assert b"".join(base64.b64decode(c.content) for c in chunks if c.content) == pcm

    # Inspect the actual assistant history in the second request.
    ids = [m["audio"]["id"] for m in requests[1] if m["role"] == "assistant" and "audio" in m]

    assert ids == [audio_id], f"{mode}: saved.id={saved.id} ids={ids} expires={saved.expires_at}"
    assert saved.id == audio_id

    if mode in ("repeat", "expiry", "both"):
        assert saved.expires_at == expires
