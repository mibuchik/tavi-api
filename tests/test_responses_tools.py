"""Round trips through the stateless Responses endpoint and a local Chat backend."""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from tavi_api.app import create_app
from tavi_api.config import GatewayConfig
from tavi_api.db import GatewayDB


class ChatServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.message: dict[str, Any] = {"role": "assistant", "content": "OK"}
        self.finish = "stop"
        self.chunks: list[dict[str, Any]] = []

    async def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(payload)
        return {"choices": [{"message": self.message, "finish_reason": self.finish}]}

    async def stream_chat_completion(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        self.requests.append(payload)
        for chunk in self.chunks:
            yield chunk


@pytest.fixture
async def gateway(tmp_path: Path) -> AsyncIterator[tuple[AsyncClient, ChatServer]]:
    cfg = GatewayConfig(db_path=tmp_path / "tools.db", max_response_text_bytes=4096)
    db = GatewayDB(cfg.db_path)
    key, _ = db.create_key("tool-sdk")
    server = ChatServer()
    app = create_app(cfg, db=db, upstream=server)  # type: ignore[arg-type]
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
            headers={"Authorization": f"Bearer {key}"},
        ) as client:
            yield client, server
    finally:
        db.close()


async def test_replay_parallel_tool_turn(gateway):
    client, server = gateway
    tools = [{"type": "function", "name": "locate", "strict": True, "parameters": {"type": "object"}}]
    calls = [
        {"id": name, "type": "function", "function": {"name": "locate", "arguments": args}}
        for name, args in (("call_a", '{"city":"Paris"}'), ("call_b", '{"city":"Dubai"}'))
    ]
    server.message = {"role": "assistant", "content": "Checking", "tool_calls": calls}
    server.finish = "tool_calls"
    first = await client.post(
        "/v1/responses",
        json={
            "input": "Locate both",
            "tools": tools,
            "parallel_tool_calls": True,
            "tool_choice": {"type": "function", "name": "locate"},
        },
    )
    assert first.status_code == 200
    history = [
        {"role": "user", "content": "Locate both"},
        *first.json()["output"],
        {"type": "function_call_output", "call_id": "call_b", "output": "UAE"},
        {
            "type": "function_call_output",
            "call_id": "call_a",
            "output": [{"type": "input_text", "text": "France"}],
        },
    ]
    server.message = {"role": "assistant", "content": "France and UAE"}
    server.finish = "stop"
    reply = await client.post("/v1/responses", json={"input": history, "tools": tools})
    assert reply.status_code == 200
    assert reply.json()["output_text"] == "France and UAE"
    assert server.requests[1]["messages"] == [
        history[0],
        {"role": "assistant", "content": "Checking", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "call_b", "content": "UAE"},
        {"role": "tool", "tool_call_id": "call_a", "content": "France"},
    ]
    assert server.requests[0]["tools"][0]["function"]["strict"] is True
    assert server.requests[0]["parallel_tool_calls"] is True
    assert server.requests[0]["tool_choice"] == {"type": "function", "function": {"name": "locate"}}


def chunk(delta, finish=None):
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


async def stream_events(client):
    response = await client.post("/v1/responses", json={"input": "Locate both", "stream": True})
    assert response.status_code == 200
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


async def test_parallel_stream_round_trip(gateway):
    client, server = gateway
    server.chunks = [
        chunk({"role": "assistant", "content": None}),
        chunk(
            {
                "tool_calls": [
                    {"index": 0, "id": "a", "function": {"name": "locate", "arguments": '{"city":'}},
                    {"index": 1, "id": "b", "function": {"name": "weather", "arguments": ""}},
                ]
            }
        ),
        chunk({"tool_calls": [{"index": 1, "function": {"arguments": "{}"}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"Париж"}'}}]}, "tool_calls"),
        {"choices": [], "usage": {"prompt_tokens": 32, "completion_tokens": 18}},
    ]
    events = await stream_events(client)
    assert [ev["type"] for ev in events] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    ]
    assert [ev["sequence_number"] for ev in events] == list(range(len(events)))
    final = events[-1]["response"]
    assert final["usage"]["total_tokens"] == 50
    assert len(final["output"]) == 2
    for i, (name, args) in enumerate([("locate", '{"city":"Париж"}'), ("weather", "{}")]):
        item = final["output"][i]
        assert item["type"] == "function_call"
        assert item["call_id"] == ("a", "b")[i]
        assert item["name"] == name
        assert item["arguments"] == args
        assert item["status"] == "completed"
        parts = [ev for ev in events if ev.get("output_index") == i]
        assert parts[0]["item"]["id"] == item["id"]
        assert parts[0]["item"]["arguments"] == ""
        assert parts[-1]["item"] == item
        assert parts[-2]["arguments"] == args
        assert all(ev["item_id"] == item["id"] for ev in parts[1:-1])
        assert "".join(ev["delta"] for ev in parts[1:-2]) == args
    reply = await client.post(
        "/v1/responses",
        json={
            "input": [
                {"role": "user", "content": "Locate both"},
                *final["output"],
                {"type": "function_call_output", "call_id": "a", "output": "Paris"},
                {"type": "function_call_output", "call_id": "b", "output": "Clear"},
            ]
        },
    )
    assert reply.status_code == 200
    assert server.requests[-1]["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"city":"Париж"}'


@pytest.mark.parametrize(
    ("finish", "reason"),
    [
        ("length", "max_output_tokens"),
        ("content_filter", "content_filter"),
    ],
)
async def test_incomplete_for_both_protocols(gateway, finish, reason):
    client, server = gateway
    server.finish = finish
    server.message = {"role": "assistant", "content": "Partial"}
    server.chunks = [chunk({"content": "Partial"}, finish)]
    events = await stream_events(client)
    assert events[-1]["type"] == "response.incomplete"
    response = await client.post("/v1/responses", json={"input": "Write a story"})
    for result in (events[-1]["response"], response.json()):
        assert result["status"] == "incomplete"
        assert result["incomplete_details"] == {"reason": reason}
        assert result["output"][0]["status"] == "incomplete"
        assert result["output_text"] == "Partial"


async def test_text_after_tool_replays_as_a_single_assistant_turn(gateway):
    client, server = gateway
    call = {"index": 0, "id": "a", "function": {"name": "locate", "arguments": "{}"}}
    server.chunks = [chunk({"tool_calls": [call]}), chunk({"content": "Checking"}, "tool_calls")]
    events = await stream_events(client)
    output = events[-1]["response"]["output"]
    assert [item["type"] for item in output] == ["function_call", "message"]
    assert output[1]["content"][0]["text"] == "Checking"
    reply = await client.post(
        "/v1/responses",
        json={
            "input": [
                {"role": "user", "content": "Locate"},
                *output,
                {"type": "function_call_output", "call_id": "a", "output": "Paris"},
            ]
        },
    )
    assert reply.status_code == 200
    messages = server.requests[-1]["messages"]
    assert len(messages) == 3
    assert messages[1]["content"] == "Checking"
    assert messages[1]["tool_calls"][0]["id"] == "a"


@pytest.mark.parametrize(
    "body",
    [
        {"input": [{"type": "function_call", "name": "read", "arguments": "{}", "call_id": "a"}]},
        {"input": [{"type": "function_call_output", "call_id": "unknown", "output": "OK"}]},
        {"input": "Continue", "previous_response_id": "resp_unknown"},
        {"input": "List", "tools": [{"type": "file_search"}]},
        {"input": "List", "tools": [{"type": "function", "function": None}]},
    ],
)
async def test_stateless_gateway_rejects_untranslatable_input(gateway, body):
    client, server = gateway
    reply = await client.post("/v1/responses", json=body)
    assert reply.status_code == 400
    assert not server.requests


@pytest.mark.parametrize(
    ("finish", "args", "terminal"),
    [
        ("length", '{"city":', "response.incomplete"),
        (None, '{"city":', "response.failed"),
        ("tool_calls", "я" * 2050, "response.failed"),
    ],
)
async def test_partial_function_arguments_are_never_finalized(gateway, finish, args, terminal):
    client, server = gateway
    call = {"index": 0, "id": "a", "function": {"name": "locate", "arguments": args}}
    server.chunks = [chunk({"tool_calls": [call]}, finish)]
    events = await stream_events(client)
    assert events[-1]["type"] == terminal
    assert events[-1]["response"]["output"][0]["status"] == "incomplete"
    assert not any(e["type"] == "response.function_call_arguments.done" for e in events)


async def test_empty_upstream_never_succeeds(gateway):
    client, server = gateway
    server.finish = "tool_calls"
    server.message = {"role": "assistant", "content": None}
    response = await client.post("/v1/responses", json={"input": "Locate"})
    assert response.json()["status"] == "failed"
    assert (await stream_events(client))[-1]["type"] == "response.failed"


@pytest.mark.parametrize(
    ("model", "flag", "budget"),
    [
        ("thread-1", False, 512),
        ("dabl-1", False, 3072),
        ("fimno-1", False, 0),
        ("thread-1", True, 8192),
        ("dabl-1", True, 8192),
        ("fimno-1", True, 3072),
        ("thread-1#ultra", False, 6144),
        ("thread-1#mega", False, 4096),
    ],
)
async def test_gateway_controls_reasoning_budget(gateway, model, flag, budget):
    client, server = gateway
    response = await client.post("/v1/responses", json={"model": model, "mega_think": flag, "input": "Hi"})
    assert response.status_code == 200
    assert server.requests[-1].get("thinking_budget_tokens", 0) == budget


async def test_tiny_max_output_does_not_reserve_more_tokens_than_available(gateway):
    client, server = gateway
    reply = await client.post(
        "/v1/responses",
        json={
            "model": "thread-1#ultra",
            "input": "Hi",
            "max_output_tokens": 4,
        },
    )
    assert reply.status_code == 200
    payload = server.requests[-1]
    assert payload.get("thinking_budget_tokens", 0) < payload["max_tokens"]
    assert payload["chat_template_kwargs"]["enable_thinking"] is False


async def test_transport_failure_preserves_id_and_does_not_finalize_function(gateway):
    from tavi_api.upstream import UpstreamError

    client, server = gateway

    async def broken_stream(payload):
        call = {"index": 0, "id": "a", "function": {"name": "locate", "arguments": "{"}}
        yield chunk({"tool_calls": [call]})
        raise UpstreamError("Disconnected")

    server.stream_chat_completion = broken_stream
    events = await stream_events(client)
    assert events[-1]["type"] == "response.failed"
    assert events[-1]["response"]["id"] == events[0]["response"]["id"]
    assert events[-1]["response"]["output"][0]["status"] == "incomplete"
    assert not any(e["type"] == "response.function_call_arguments.done" for e in events)
    # A failed stream must release the single gateway lease.
    assert (await client.post("/v1/responses", json={"input": "Again"})).status_code == 200
