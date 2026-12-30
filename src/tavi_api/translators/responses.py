"""OpenAI Responses API (`/v1/responses`) <-> Chat Completions translator."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from typing import Any

from tavi_api.router import RouteDecision, clamp_thinking_budget
from tavi_api.upstream import estimate_text_tokens


def is_safe_media_url(url: str, *, allow_remote: bool = False) -> bool:
    """Allow inline data:image/* URIs by default; only permit http(s) URLs when explicitly opted in."""
    cleaned = url.strip().lower()
    if cleaned.startswith("data:image/"):
        return True
    return bool(allow_remote and cleaned.startswith(("https://", "http://")))


def _required_string(item: dict[str, Any], key: str) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{item.get('type', 'item')} requires a non-empty {key}")
    return value


def _tool_output(item: dict[str, Any]) -> str:
    output = item.get("output")
    if isinstance(output, str):
        return output
    if isinstance(output, list) and all(
        isinstance(part, dict) and part.get("type") == "input_text" and isinstance(part.get("text"), str)
        for part in output
    ):
        return "\n".join(part["text"] for part in output)
    raise ValueError("function_call_output requires a string or input_text parts")


def _assistant_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(part, dict) and part.get("type") in ("text", "output_text") for part in content
    ):
        return "\n".join(str(part.get("text") or "") for part in content)
    raise ValueError("Expected assistant text next to a function call")


def responses_to_chat_request(
    body: dict[str, Any],
    route: RouteDecision,
    *,
    allow_remote_media: bool = False,
) -> dict[str, Any]:
    """Translate OpenAI Responses API payload to Chat Completions payload."""
    messages: list[dict[str, Any]] = []
    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages.append({"role": "system", "content": instructions.strip()})

    if body.get("previous_response_id") or body.get("conversation"):
        raise ValueError("This endpoint is stateless. Replay the full conversation in input.")
    raw_input = body.get("input")
    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        pending: set[str] = set()
        for item in raw_input:
            itype = item.get("type") if isinstance(item, dict) else None
            if itype == "reasoning":
                continue
            if pending and itype not in ("function_call", "function_call_output"):
                # Chat combines text and concurrent calls in the same assistant turn,
                # even if the Responses stream emitted its text after the first call.
                if isinstance(item, dict) and item.get("role") == messages[-1]["role"] == "assistant":
                    text = _assistant_text(item.get("content"))
                    prior = messages[-1].get("content") or ""
                    messages[-1]["content"] = _assistant_text(prior) + text
                    continue
                raise ValueError("Missing function_call_output for a pending call")
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            if itype == "function_call":
                if item.get("status") == "incomplete":
                    raise ValueError("Cannot replay an incomplete function call")
                call_id = _required_string(item, "call_id")
                if call_id in pending or (pending and messages[-1]["role"] != "assistant"):
                    raise ValueError("Group distinct function calls before their outputs")
                pending.add(call_id)
                if not messages or messages[-1]["role"] != "assistant":
                    messages.append({"role": "assistant", "content": None})
                messages[-1].setdefault("tool_calls", []).append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": _required_string(item, "name"),
                            "arguments": _required_string(item, "arguments"),
                        },
                    }
                )
                continue
            if itype == "function_call_output":
                call_id = _required_string(item, "call_id")
                if call_id not in pending:
                    raise ValueError("function_call_output must reference a pending call_id")
                pending.remove(call_id)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": _tool_output(item),
                    }
                )
                continue
            if itype not in ("message", None):
                raise ValueError("Expected a message, function call or function output")
            role = str(item.get("role") or "user")
            content = item.get("content")
            if isinstance(content, list):
                oa_parts: list[dict[str, Any]] = []
                for c in content:
                    if not isinstance(c, dict):
                        continue
                    ctype = c.get("type")
                    if ctype in {"input_text", "output_text", "text"}:
                        oa_parts.append({"type": "text", "text": str(c.get("text") or "")})
                    elif ctype in {"input_image", "image_url"}:
                        img_val = c.get("image_url")
                        url = img_val.get("url") if isinstance(img_val, dict) else str(img_val or "")
                        if url:
                            if not is_safe_media_url(url, allow_remote=allow_remote_media):
                                raise ValueError(
                                    "Remote media URLs are disabled by default. "
                                    "Use inline data:image/* URIs or enable allow_remote_media_urls."
                                )
                            oa_parts.append({"type": "image_url", "image_url": {"url": url}})
                if oa_parts and all(p.get("type") == "text" for p in oa_parts):
                    messages.append({"role": role, "content": "\n".join(p["text"] for p in oa_parts)})
                else:
                    messages.append({"role": role, "content": oa_parts or ""})
            else:
                messages.append({"role": role, "content": str(content or "")})
        if pending:
            raise ValueError("Missing function_call_output for a pending call")

    payload: dict[str, Any] = {
        "model": route.upstream_model,
        "messages": messages,
        "stream": bool(body.get("stream", False)),
        "reasoning_effort": route.reasoning_effort,
    }
    max_tok = body.get("max_output_tokens")
    if max_tok is None:
        max_tok = body.get("max_tokens")
    if max_tok is not None:
        if not isinstance(max_tok, int) or isinstance(max_tok, bool) or max_tok < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        payload["max_tokens"] = max_tok

    if route.reasoning_effort == "none" or (max_tok is not None and max_tok <= 8):
        # The backend's smallest supported budget is eight thinking tokens.
        payload["reasoning_effort"] = "none"
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        clamped_budget = clamp_thinking_budget(route.thinking_budget, max_tokens=max_tok)
        if clamped_budget and clamped_budget > 0:
            payload["thinking_budget_tokens"] = clamped_budget
            payload["reasoning_budget_message"] = (
                "\n\nConsidering the limited time by the user, "
                "I have to give the solution based on the thinking directly now.\n"
            )
    if body.get("temperature") is not None:
        payload["temperature"] = float(body["temperature"])
    if body.get("top_p") is not None:
        payload["top_p"] = float(body["top_p"])
    if isinstance(body.get("tools"), list) and body["tools"]:
        oa_tools = []
        for t in body["tools"]:
            if not isinstance(t, dict) or t.get("type") != "function":
                raise ValueError("Only function tools are supported")
            fn = t.get("function", t)
            if not isinstance(fn, dict) or not fn.get("name"):
                raise ValueError("Expected a named function tool")
            definition = {"name": _required_string(fn, "name")}
            for key in ("parameters", "description", "strict"):
                if fn.get(key) is not None:
                    definition[key] = fn[key]
            oa_tools.append({"type": "function", "function": definition})
        if oa_tools:
            payload["tools"] = oa_tools
    if "parallel_tool_calls" in body and body["parallel_tool_calls"] is not None:
        payload["parallel_tool_calls"] = body["parallel_tool_calls"]
    choice = body.get("tool_choice")
    if choice is not None:
        if isinstance(choice, dict) and choice.get("type") == "function":
            choice = {"type": "function", "function": {"name": _required_string(choice, "name")}}
        elif choice not in ("none", "required", "auto"):
            raise ValueError("Unsupported tool_choice")
        payload["tool_choice"] = choice
    return payload


def _status(finish: str | None) -> dict[str, Any]:
    if finish in ("stop", "tool_calls", "function_call"):
        return {"status": "completed", "incomplete_details": None, "error": None}
    if finish in ("length", "content_filter"):
        reason = "max_output_tokens" if finish == "length" else "content_filter"
        return {"status": "incomplete", "incomplete_details": {"reason": reason}, "error": None}
    return {
        "status": "failed",
        "error": {"code": "server_error", "message": "The upstream did not finish the response."},
        "incomplete_details": None,
    }


def _usage(in_tok: int, out_tok: int) -> dict[str, int]:
    return {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok}


def _text_part(text: str) -> dict[str, Any]:
    return {"type": "output_text", "text": text, "annotations": [], "logprobs": []}


def _message() -> dict[str, Any]:
    return {
        "id": f"msg_{uuid.uuid4().hex[:20]}",
        "type": "message",
        "status": "in_progress",
        "role": "assistant",
        "content": [],
    }


def _function_call(tc: dict[str, Any]) -> dict[str, Any]:
    fn = tc.get("function") or {}
    return {
        "id": f"fc_{uuid.uuid4().hex[:16]}",
        "type": "function_call",
        "status": "in_progress",
        "call_id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:16]}"),
        "name": str(fn.get("name") or ""),
        "arguments": "",
    }


def _response(model: str) -> dict[str, Any]:
    return {
        "id": f"resp_{uuid.uuid4().hex[:20]}",
        "object": "response",
        "created_at": int(time.time()),
        "status": "in_progress",
        "model": model,
        "output": [],
        "error": None,
        "incomplete_details": None,
        "store": False,
        "usage": None,
    }


def _tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    if message.get("tool_calls"):
        return message["tool_calls"]
    if message.get("function_call"):
        return [{"index": 0, "function": message["function_call"]}]
    return []


def chat_to_responses_object(oa_resp: dict[str, Any], *, requested_model: str) -> dict[str, Any]:
    """Translate Chat Completions JSON response into an OpenAI Responses API response object."""
    choice = (oa_resp.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = str(message.get("content") or "")
    tool_calls = _tool_calls(message)
    usage = oa_resp.get("usage") or {}
    result = _response(requested_model)
    finish = choice.get("finish_reason")
    if finish in ("tool_calls", "function_call") and not tool_calls:
        finish = None
    result.update(_status(finish))
    result["output_text"] = text
    if text or not tool_calls:
        result["output"].append({**_message(), "content": [_text_part(text)]})
    for tc in tool_calls:
        item = _function_call(tc)
        item["arguments"] = str((tc.get("function") or {}).get("arguments") or "")
        result["output"].append(item)
    for item in result["output"]:
        item["status"] = "completed" if result["status"] == "completed" else "incomplete"
    result["usage"] = _usage(int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0))
    return result


class ResponsesStream:
    """Assemble the final response, retaining separate IDs for items and upstream tool calls."""

    def __init__(self, model: str, max_bytes: int) -> None:
        self.response = _response(model)
        self.output: list[dict[str, Any]] = self.response["output"]
        self.text_index: int | None = None
        self.calls: dict[int, int] = {}  # Chat tool index -> Responses output index
        self.parts: list[list[str]] = []
        self.max_bytes = max_bytes
        self.remaining = max_bytes
        self.sequence = 0

    def event(self, event: str, **fields: Any) -> str:
        payload = {"type": event, "sequence_number": self.sequence, **fields}
        self.sequence += 1
        return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def add(self, item: dict[str, Any]) -> str:
        index = len(self.output)
        self.output.append(item)
        self.parts.append([])
        return self.event("response.output_item.added", output_index=index, item=item)

    def address(self, index: int) -> dict[str, Any]:
        return {"output_index": index, "item_id": self.output[index]["id"]}

    def consume(self, text: str) -> None:
        self.remaining -= len(text.encode("utf-8"))
        if self.remaining < 0:
            raise OverflowError("Responses stream buffer limit exceeded")

    def text(self, fragment: str) -> Iterator[str]:
        self.consume(fragment)
        if self.text_index is None:
            self.text_index = len(self.output)
            yield self.add(_message())
            yield self.event(
                "response.content_part.added",
                **self.address(self.text_index),
                content_index=0,
                part=_text_part(""),
            )
        if fragment:
            self.parts[self.text_index].append(fragment)
            yield self.event(
                "response.output_text.delta",
                **self.address(self.text_index),
                content_index=0,
                delta=fragment,
                logprobs=[],
            )

    def tool(self, tc: dict[str, Any], position: int) -> Iterator[str]:
        index = tc.get("index", position)
        if not isinstance(index, int) or index < 0:
            raise ValueError("Invalid tool index")
        fn = tc.get("function") or {}
        if index not in self.calls:
            item = _function_call(tc)
            self.consume(item["name"] + item["call_id"] + item["id"])
            self.calls[index] = len(self.output)
            yield self.add(item)
        output_index = self.calls[index]
        item = self.output[output_index]
        if tc.get("id") and item["call_id"] != tc["id"]:
            raise ValueError("Tool ID changed during streaming")
        if fn.get("name") and fn["name"] != item["name"]:
            self.consume(fn["name"])
            item["name"] += fn["name"]
        args = fn.get("arguments")
        if args:
            self.consume(args)
            self.parts[output_index].append(args)
            yield self.event(
                "response.function_call_arguments.delta", **self.address(output_index), delta=args
            )

    def finish(self, reason: str | None, usage: dict[str, int]) -> Iterator[str]:
        if reason == "stop" and not self.output:
            yield from self.text("")
        if reason in ("tool_calls", "function_call") and not self.calls:
            reason = None
        if any(not self.output[i]["name"] for i in self.calls.values()):
            reason = None
        self.response.update(_status(reason))
        status = self.response["status"]
        self.response["output_text"] = ""
        for i, item in enumerate(self.output):
            value = "".join(self.parts[i])
            item["status"] = "completed" if status == "completed" else "incomplete"
            if item["type"] == "message":
                self.response["output_text"] = value
                item["content"] = [_text_part(value)]
                yield self.event(
                    "response.output_text.done", **self.address(i), content_index=0, text=value, logprobs=[]
                )
                yield self.event(
                    "response.content_part.done", **self.address(i), content_index=0, part=item["content"][0]
                )
            else:
                item["arguments"] = value
                if status == "completed":
                    yield self.event(
                        "response.function_call_arguments.done",
                        **self.address(i),
                        name=item["name"],
                        arguments=value,
                    )
            yield self.event("response.output_item.done", output_index=i, item=item)
        self.response["usage"] = _usage(usage["prompt_tokens"], usage["completion_tokens"])
        yield self.event(f"response.{status}", response=self.response)

    async def events(
        self, oa_stream: AsyncIterator[dict[str, Any]], usage_out: dict[str, int]
    ) -> AsyncIterator[str]:
        usage_out.setdefault("prompt_tokens", 0)
        usage_out.setdefault("completion_tokens", 0)
        yield self.event("response.created", response=self.response)
        yield self.event("response.in_progress", response=self.response)
        finish = None
        reported = False
        async for chunk in oa_stream:
            if chunk.get("error"):
                finish = None
                break
            usage = chunk.get("usage") or {}
            if usage.get("prompt_tokens") is not None:
                usage_out["prompt_tokens"] = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                usage_out["completion_tokens"] = int(usage["completion_tokens"])
                reported = True
            choices = chunk.get("choices") or []
            if not choices:
                continue  # Usage can arrive in a separate chunk after finish_reason.
            delta = choices[0].get("delta") or {}
            if choices[0].get("finish_reason"):
                finish = choices[0]["finish_reason"]
            try:
                if delta.get("content"):
                    for event in self.text(delta["content"]):
                        yield event
                for i, tc in enumerate(_tool_calls(delta)):
                    for event in self.tool(tc, i):
                        yield event
            except (ValueError, OverflowError):
                finish = None
                break
            if not reported:
                usage_out["completion_tokens"] = max(0, (self.max_bytes - self.remaining + 3) // 4)
        if not reported:
            usage_out["completion_tokens"] = sum(estimate_text_tokens("".join(parts)) for parts in self.parts)
        for event in self.finish(finish, usage_out):
            yield event


async def stream_chat_to_responses(
    oa_stream: AsyncIterator[dict[str, Any]],
    *,
    requested_model: str,
    usage_out: dict[str, int],
    max_text_bytes: int = 2 * 1024 * 1024,
) -> AsyncIterator[str]:
    """Translate Chat SSE deltas, accounting for text and parallel tool calls in one buffer limit."""
    stream = ResponsesStream(requested_model, max_text_bytes)
    async for event in stream.events(oa_stream, usage_out):
        yield event
