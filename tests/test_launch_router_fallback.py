"""Tests for Tavi API: launch CLI, smart auto-router, route explain, and fail-closed fallback."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from tavi_api.app import create_app
from tavi_api.cli import build_launch_spec, main
from tavi_api.config import GatewayConfig
from tavi_api.db import GatewayDB
from tavi_api.router import resolve_route
from tavi_api.upstream import UpstreamClient, is_valid_fallback_url


def test_smart_auto_router_and_fast_mode() -> None:
    cfg = GatewayConfig()

    # Quick summary/translation prompt -> Fimno 1
    quick = resolve_route(
        "tavi-auto",
        cfg,
        messages=[{"role": "user", "content": "Summarize this paragraph briefly"}],
    )
    assert quick.upstream_model == cfg.fimno_model
    assert quick.reason == "auto_quick_lem"

    # Short coding prompt -> Fimno 1 ultra_low (backward compatible)
    code_short = resolve_route(
        "tavi-auto",
        cfg,
        messages=[{"role": "user", "content": "Write a 3-line Python sum"}],
    )
    assert code_short.upstream_model == cfg.fimno_model
    assert code_short.effort == "ultra_low"

    # Tool-calling request -> Fimno 1 high
    tools_req = resolve_route(
        "tavi-auto",
        cfg,
        messages=[{"role": "user", "content": "Read package.json and check deps"}],
        has_tools=True,
    )
    assert tools_req.upstream_model == cfg.fimno_model
    assert tools_req.effort == "high"
    assert tools_req.reason == "auto_tools_lem"

    # Heavy RU architectural prompt -> Dabl 1
    heavy_ru = resolve_route(
        "tavi-auto",
        cfg,
        messages=[{"role": "user", "content": "Проведи аудит уязвимостей и системный дизайн очереди"}],
    )
    assert heavy_ru.upstream_model == cfg.dabl_model
    assert heavy_ru.reason == "auto_heavy_ion"

    assert resolve_route("xall-fast", cfg).upstream_model == cfg.fimno_model
    assert resolve_route("xall-auto", cfg, mega_think=True).upstream_model == cfg.dabl_model


def test_fallback_url_validation_is_fail_closed() -> None:
    assert is_valid_fallback_url("https://api.openai.com/v1") is True
    assert is_valid_fallback_url("http://127.0.0.1:9000/v1") is True
    assert is_valid_fallback_url("http://localhost:8080") is True
    assert is_valid_fallback_url("http://api.openai.com/v1") is False
    assert is_valid_fallback_url("https://169.254.169.254/latest") is False
    assert is_valid_fallback_url("https://10.0.0.5/v1") is False
    assert is_valid_fallback_url("file:///etc/passwd") is False
    assert is_valid_fallback_url("") is False


@pytest.mark.asyncio
async def test_outage_fallback_triggers_only_on_5xx_and_sanitizes_payload(tmp_path: Path) -> None:
    db = GatewayDB(tmp_path / "fb.db")
    cfg = GatewayConfig(
        db_path=tmp_path / "fb.db",
        upstream_url="http://127.0.0.1:19991",
        fallback_url="https://fallback.example.com/v1",
        fallback_api_key="sk-fallback-secret",
        fallback_model="gpt-fallback-mini",
        exclusive_vram_guard=False,
    )
    seen_fallback_requests: list[tuple[str, str, dict]] = []

    def transport_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "127.0.0.1":
            body = json.loads(request.content)
            if body.get("messages", [{}])[0].get("content") == "trigger-400":
                return httpx.Response(400, json={"error": "bad prompt"})
            return httpx.Response(503, json={"error": "backend overloaded"})
        if request.url.host == "fallback.example.com":
            body = json.loads(request.content)
            seen_fallback_requests.append(
                (str(request.url), request.headers.get("authorization", ""), body)
            )
            if body.get("stream"):
                return httpx.Response(
                    200,
                    text=(
                        'data: {"id":"fb-s","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"fallback stream"}}]}\n\n'
                        'data: {"id":"fb-s","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\n'
                        "data: [DONE]\n\n"
                    ),
                )
            return httpx.Response(
                200,
                json={
                    "id": "fb-1",
                    "object": "chat.completion",
                    "model": "gpt-fallback-mini",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "from fallback"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport_handler)) as http:
        upstream = UpstreamClient(cfg, client=http)
        app = create_app(cfg, db=db, upstream=upstream)
        key, _ = db.create_key("fb-tester")

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # 1. Explain route endpoint works with auth
            r_exp = await client.post(
                "/v1/routes/explain",
                json={"model": "tavi-auto", "messages": [{"role": "user", "content": "Summarize briefly"}]},
                headers={"Authorization": f"Bearer {key}"},
            )
            assert r_exp.status_code == 200
            assert r_exp.json()["upstream_model"] == cfg.fimno_model
            assert r_exp.json()["fallback_configured"] is True

            # 2. Primary 503 fails over cleanly to fallback and strips local llama.cpp keys
            r_ok = await client.post(
                "/v1/chat/completions",
                json={"model": "fimno-1", "messages": [{"role": "user", "content": "hello"}]},
                headers={"Authorization": f"Bearer {key}"},
            )
            assert r_ok.status_code == 200
            assert r_ok.headers.get("X-Tavi-Fallback") == "true"
            assert r_ok.headers.get("X-Tavi-Routed-Model") == "gpt-fallback-mini"
            assert r_ok.json()["choices"][0]["message"]["content"] == "from fallback"
            assert len(seen_fallback_requests) == 1
            fb_url, fb_auth, fb_body = seen_fallback_requests[0]
            assert fb_url == "https://fallback.example.com/v1/chat/completions"
            assert fb_auth == "Bearer sk-fallback-secret"
            assert "chat_template_kwargs" not in fb_body
            assert "thinking_budget_tokens" not in fb_body

            # 3. Streaming outage before first chunk also fails over seamlessly
            r_stream = await client.post(
                "/v1/chat/completions",
                json={"model": "fimno-1", "stream": True, "messages": [{"role": "user", "content": "stream me"}]},
                headers={"Authorization": f"Bearer {key}"},
            )
            assert r_stream.status_code == 200
            assert "fallback stream" in r_stream.text

            # 4. Primary 400 client error must NOT trigger fallback
            r_400 = await client.post(
                "/v1/chat/completions",
                json={"model": "fimno-1", "messages": [{"role": "user", "content": "trigger-400"}]},
                headers={"Authorization": f"Bearer {key}"},
            )
            assert r_400.status_code == 400
            assert len(seen_fallback_requests) == 2

            logs = db.get_recent_logs(limit=5)
            assert any(row["routed_model"] == "fallback:gpt-fallback-mini" for row in logs)
    db.close()


@pytest.mark.asyncio
async def test_automatic_fallback_requires_supported_local_id() -> None:
    cfg = GatewayConfig(fallback_url="https://fallback.example.com/v1")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: pytest.fail("unexpected request"))) as http:
        upstream = UpstreamClient(cfg, client=http)
        for alias in ("xallbi-unknown:latest", "xallmi-unused#high", "xall-unknown"):
            cfg.fallback_model = alias
            assert not upstream.fallback_configured()
        for alias in ("vendor/xallbi-unknown", "dabl-1", "fimno-1", "thread-1"):
            cfg.fallback_model = alias
            assert upstream.fallback_configured()


@pytest.mark.parametrize("alias,transport", [
    ("thread-1#high", "xallbi-nam#high"), ("Dabl 1", "xallbi-ion"), ("xallmi-lem:latest", "xallmi-lem"),
    ("xall-auto", "xall-auto"), ("tavi-auto", "xall-auto"), ("Tavi Auto", "xall-auto"),
])
def test_launch_tavi_code_model_selection(alias: str, transport: str, monkeypatch: pytest.MonkeyPatch) -> None:
    existing = {"providers": {"other": {"settings": {"apiKey": "preserve"}}}, "theme": "light"}
    monkeypatch.setenv("TAVI_CONFIG_CONTENT", json.dumps(existing))
    cfg = GatewayConfig(port=9007)
    argv, env = build_launch_spec(cfg, "tavi", key="test", model=alias, executable="tavi")
    assert argv == ["tavi", "--standalone"]
    content = json.loads(env["TAVI_CONFIG_CONTENT"])
    assert content["model"] == f"tavi-api/{transport}"
    assert content["theme"] == "light"
    assert content["providers"]["other"] == existing["providers"]["other"]
    provider = content["providers"]["tavi-api"]
    assert provider["name"] == "Tavi API"
    assert provider["package"] == "@aperfold/ai/providers/openai-compatible"
    assert provider["settings"]["apiKey"] == "{env:TAVI_API_KEY}"
    assert env["TAVI_API_KEY"] == "test"
    assert provider["models"]["xall-auto"]["name"] == "Tavi Auto"
    assert provider["settings"]["baseURL"] == "http://127.0.0.1:9007/v1"
    assert provider["models"]["xallbi-nam"]["name"] == "Thread 1"
    for command in ("run", "mini"):
        argv, _ = build_launch_spec(
            cfg, "tavi", key="test", model=alias, executable="tavi", extra_args=["--", command, "hello"]
        )
        assert argv[1] == command
        assert argv.count("--standalone") == 1
        assert argv[argv.index("--model") + 1] == f"tavi-api/{transport}"
        assert argv[-1] == "hello"
    argv, _ = build_launch_spec(
        cfg, "tavi", key="test", model=alias, executable="tavi", extra_args=["run", "--model", "vendor/model"]
    )
    assert argv == ["tavi", "run", "--model", "vendor/model"]


def test_launch_tavi_code_rejects_conflicting_server_or_malformed_config(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = GatewayConfig()
    with pytest.raises(ValueError, match="--server"):
        build_launch_spec(cfg, "tavi", key="test", model="thread-1", executable="tavi", extra_args=["--server=other"])
    for malformed in ("{broken", "[]", '{"providers":[]}'):
        monkeypatch.setenv("TAVI_CONFIG_CONTENT", malformed)
        with pytest.raises(ValueError, match="TAVI_CONFIG_CONTENT"):
            build_launch_spec(cfg, "tavi", key="test", model="thread-1", executable="tavi")


def test_build_launch_spec_and_cli_dry_run_and_route(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TAVI_API_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("TAVI_API_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr("tavi_api.cli.shutil.which", lambda _: "/usr/bin/opencode")
    monkeypatch.setattr("tavi_api.cli._is_gateway_healthy", lambda *args: pytest.fail("unexpected gateway probe"))
    cfg = GatewayConfig(config_dir=tmp_path / "cfg", data_dir=tmp_path / "data")
    argv_claude, env_claude = build_launch_spec(
        cfg,
        "claude",
        key="tavi_sk_test123",
        model="xall-auto",
        extra_args=["--", "-p", "hi"],
        executable="/usr/bin/claude",
    )
    assert argv_claude == ["/usr/bin/claude", "-p", "hi"]
    assert env_claude["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8787"
    assert env_claude["ANTHROPIC_MODEL"] == "xall-auto"
    assert env_claude["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"

    argv_aider, env_aider = build_launch_spec(
        cfg,
        "aider",
        key="tavi_sk_test123",
        model="fimno-1",
        executable="/usr/bin/aider",
    )
    assert argv_aider == ["/usr/bin/aider", "--model", "openai/fimno-1"]
    assert env_aider["OPENAI_API_BASE"] == "http://127.0.0.1:8787/v1"

    # Route CLI returns valid JSON
    rc_route = main(["route", "Design a distributed deadlock-free queue", "--model", "xall-auto"])
    assert rc_route == 0
    out_route = json.loads(capsys.readouterr().out)
    assert out_route["upstream_model"] == "xallbi-ion:latest"
    assert out_route["reason"] == "auto_heavy_ion"
    assert out_route["display_name"] == "Dabl 1"

    # Launch dry-run redacts API key
    cfg_file = tmp_path / "cfg" / "config.json"
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(json.dumps({"host": "127.0.0.1", "port": 8787}), encoding="utf-8")
    rc_launch = main(
        [
            "--config",
            str(cfg_file),
            "launch",
            "opencode",
            "--key",
            "tavi_sk_secret_value",
            "--dry-run",
        ]
    )
    captured = capsys.readouterr()
    assert rc_launch == 0
    data = json.loads(captured.out)
    assert data["env"]["OPENAI_API_KEY"] == "<redacted>"
    assert "tavi_sk_secret_value" not in captured.out
    monkeypatch.setenv("TAVI_CONFIG_CONTENT", '{"providers":{"other":{"settings":{"apiKey":"hidden-value"}}}}')
    rc_code = main(["launch", "tavi", "--model", "thread-1", "--key", "test-value", "--dry-run"])
    assert rc_code == 0
    dry_run = capsys.readouterr().out
    assert "hidden-value" not in dry_run and "test-value" not in dry_run
    assert json.loads(dry_run)["env"]["TAVI_CONFIG_CONTENT"] == "<redacted>"
    rc_run = main(["launch", "tavi", "--model", "thread-1#high", "--dry-run", "--", "run", "test"])
    assert rc_run == 0
    assert json.loads(capsys.readouterr().out)["argv"][1:] == [
        "run", "--model", "tavi-api/xallbi-nam#high", "--standalone", "test"
    ]
    assert not cfg.personal_key_path().exists()
