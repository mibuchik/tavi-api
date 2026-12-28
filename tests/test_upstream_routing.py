import json

import httpx
import pytest

from tavi_api.config import load_config
from tavi_api.router import UnknownModelError, build_model_catalog, resolve_route
from tavi_api.upstream import UpstreamClient


@pytest.mark.asyncio
async def test_dabl_and_thread_route_to_secondary_and_fimno_to_primary(monkeypatch, tmp_path):
    monkeypatch.setenv("TAVI_API_SECONDARY_UPSTREAM_URL", "http://secondary.test/")
    cfg = load_config(tmp_path / "config.json")
    cfg.upstream_url = "http://primary.test"
    cfg.exclusive_vram_guard = False

    def upstream(request):
        host = request.url.host
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1] if host == "secondary.test" else [1, 2]})
        if json.loads(request.content).get("stream") is True:
            return httpx.Response(200, text=f'data: {{"backend":"{host}"}}\n\ndata: [DONE]\n\n')
        return httpx.Response(200, json={"backend": host})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as http:
        client = UpstreamClient(cfg, http)
        assert await client.chat_completion({"model": "xallbi-ion:latest"}) == {"backend": "secondary.test"}
        assert await client.chat_completion({"model": "xallbi-nam:latest"}) == {"backend": "secondary.test"}
        assert await client.chat_completion({"model": "xallmi-lem:latest"}) == {"backend": "primary.test"}
        assert [event async for event in client.stream_chat_completion({"model": "xallbi-nam:latest"})] == [
            {"backend": "secondary.test"}
        ]
        assert await client.tokenize_count("sample text", model="xallbi-nam:latest") == 1
        assert await client.tokenize_count("sample text", model="xallmi-lem:latest") == 2


@pytest.mark.asyncio
async def test_peer_upstream_unloaded_when_switching_between_9b_and_moe(tmp_path):
    cfg = load_config(tmp_path / "config.json")
    cfg.upstream_url = "http://primary.test"
    cfg.secondary_upstream_url = "http://secondary.test"
    cfg.ollama_url = "http://ollama.test"
    cfg.exclusive_vram_guard = True
    unloaded: list[tuple[str, str]] = []

    def handler(request):
        host = request.url.host
        if host == "ollama.test":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/v1/models":
            if host == "primary.test":
                status = "unloaded" if unloaded else "loaded"
                return httpx.Response(200, json={"data": [{"id": "xallmi-lem", "status": {"value": status}}]})
            return httpx.Response(200, json={"data": [{"id": "xallbi-nam", "status": {"value": "unloaded"}}]})
        if request.url.path == "/models/unload":
            body = json.loads(request.content)
            unloaded.append((host, body["model"]))
            return httpx.Response(200, json={"success": True})
        return httpx.Response(200, json={"backend": host})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = UpstreamClient(cfg, http)
        res = await client.chat_completion({"model": "xallbi-nam:latest"})
        assert res == {"backend": "secondary.test"}
        assert unloaded == [("primary.test", "xallmi-lem")]


def test_only_current_local_models_are_advertised_and_accepted(tmp_path):
    cfg = load_config(tmp_path / "config.json")
    unknown = ["xallmi-unused", "xallbi-invalid:latest", "XALLMI-UNUSED#high", "xall-unknown", "tavi-unavailable"]
    catalog = build_model_catalog(cfg, [
        *unknown, "xallbi-nam:latest", "xallbi-ion:latest", "xallmi-lem:latest",
        "vendor/xallbi-invalid", "custom", "custom",
    ])
    ids = [entry["id"] for entry in catalog]
    assert ids[:3] == ["xallbi-nam", "xallbi-ion", "xallmi-lem"]
    assert [entry["name"] for entry in catalog[:3]] == ["Thread 1", "Dabl 1", "Fimno 1"]
    assert "xall-auto" in ids
    assert not set(unknown).intersection(ids)
    assert not any(mid.endswith(":latest") for mid in ids)
    assert "vendor/xallbi-invalid" in ids and ids.count("custom") == 1
    for alias in unknown:
        with pytest.raises(UnknownModelError):
            resolve_route(alias, cfg)
    assert resolve_route("vendor/xallbi-invalid", cfg).upstream_model == "vendor/xallbi-invalid"
    assert resolve_route("provider/thread-1", cfg).upstream_model == "provider/thread-1"


@pytest.mark.parametrize("name,old", [
    ("Thread 1", "xallbi-nam"), ("Dabl 1", "xallbi-ion"), ("Fimno 1", "xallmi-lem")
])
def test_public_names_and_slugs_preserve_route_and_effort(tmp_path, name, old):
    cfg = load_config(tmp_path / "config.json")
    slug = name.lower().replace(" ", "-")
    for alias in (name, slug, f"{slug}:latest"):
        previous = resolve_route(old, cfg)
        route = resolve_route(alias, cfg)
        assert (route.upstream_model, route.effort) == (previous.upstream_model, previous.effort)
        assert resolve_route(f"{alias}#ultra", cfg).effort == "ultra"
    custom = f"vendor/{slug}"
    assert resolve_route(custom, cfg).upstream_model == custom
    assert [entry["id"] for entry in build_model_catalog(cfg, [slug, custom]) if entry["owned_by"] == "xall-turbo"] == [custom]
