"""Model routing, Claude/OpenAI alias mapping, and Tavi effort profile resolution."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from tavi_api.config import GatewayConfig
from tavi_api.models import (
    AUTO_IDS,
    CATALOG_NAMES,
    DABL_ID,
    FAST_IDS,
    FIMNO_ID,
    PUBLIC_MODELS,
    THREAD_ID,
    base_id,
    is_supported_model,
    local_model_id,
)

VALID_EFFORTS = ("ultra_low", "low", "advanced", "high", "mega", "ultra", "over_ultra")


class UnknownModelError(ValueError):
    """Unsupported built-in model ID in the reserved local namespace."""


EFFORT_TO_REASONING: dict[str, tuple[str, int | None]] = {
    "ultra_low": ("none", 0),
    "low": ("low", 512),
    "advanced": ("low", 1536),
    "high": ("high", 3072),
    "mega": ("high", 4096),
    "ultra": ("xhigh", 6144),
    "over_ultra": ("xhigh", 8192),
}


def clamp_thinking_budget(
    route_budget: int | None,
    *,
    max_tokens: int | None = None,
    requested_budget: Any = None,
) -> int | None:
    """Guarantee thinking_budget_tokens stays strictly below max_tokens so </think> always closes cleanly."""
    if route_budget == 0:
        return None

    req_int: int | None = None
    if isinstance(requested_budget, int) and not isinstance(requested_budget, bool):
        req_int = requested_budget
    elif isinstance(requested_budget, str) and requested_budget.lstrip("-").isdigit():
        req_int = int(requested_budget)

    if req_int == 0:
        return 0
    if req_int is not None and req_int > 0:
        desired = req_int
    else:
        # Replace unlimited (-1) or omitted budget with bounded route budget (max 8192)
        desired = route_budget if (route_budget is not None and route_budget > 0) else 8192

    if max_tokens is not None and max_tokens > 0:
        if max_tokens >= 16384:
            cap = max_tokens - 8192
        elif max_tokens >= 2048:
            cap = min(8192, max_tokens - max(1024, max_tokens // 3))
        elif max_tokens > 64:
            cap = max(32, (max_tokens * 2) // 3)
        else:
            cap = max(8, max_tokens // 2)
        desired = min(desired, cap)

    return max(8, desired)

_REASONING_EFFORT_CANON: dict[str, str] = {
    "off": "none",
    "none": "none",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}


def normalize_upstream_reasoning_effort(raw_effort: str | None, fallback: str = "high") -> str:
    """Normalize client/OpenAI reasoning_effort values to Qwen4/Qwen3.5 safe levels ('none', 'low', 'high', 'xhigh')."""
    if not raw_effort:
        return _REASONING_EFFORT_CANON.get(fallback, "high")
    norm = raw_effort.strip().lower().replace("-", "_")
    return _REASONING_EFFORT_CANON.get(norm, _REASONING_EFFORT_CANON.get(fallback, "high"))

_HEAVY_HINTS_RE = re.compile(
    r"\b(architect|architecture|refactor|migration|distributed|deadlock|race condition|"
    r"security audit|cve|root cause|multi-file|concurrency|lock-free|formal proof|"
    r"memory leak|performance bottleneck|system design|"
    r"архитектур|рефакторинг|миграц|дедлок|аудит|уязвимост|многопоточ|утечк\w*\s+памят|"
    r"проектирован|системн\w+\s+дизайн)\b",
    re.IGNORECASE,
)

_QUICK_CHAT_HINTS_RE = re.compile(
    r"\b(summarize|summary|translate|tldr|tl;dr|rephrase|grammar|explain briefly|"
    r"переведи|кратко|перефразируй|резюме|объясни коротко)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class RouteDecision:
    requested_model: str
    upstream_model: str
    effort: str
    reasoning_effort: str
    thinking_budget: int | None
    mega_think: bool
    reason: str

    @property
    def display_name(self) -> str:
        model_id = local_model_id(self.upstream_model)
        return PUBLIC_MODELS[model_id] if model_id else self.upstream_model


def _parse_model_variant(model_name: str) -> tuple[str, str | None]:
    raw = (model_name or "tavi-auto").strip()
    if "#" in raw:
        base, variant = raw.split("#", 1)
        norm = variant.strip().lower().replace("-", "_")
        if norm in VALID_EFFORTS:
            return base.strip(), norm
        return base.strip(), None
    return raw, None


def _extract_prompt_stats(messages: list[dict[str, Any]] | None) -> tuple[int, str]:
    if not messages:
        return 0, ""
    total_chars = 0
    tail_text_parts: list[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total_chars += len(content)
            if msg.get("role") == "user":
                tail_text_parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    txt = str(block.get("text") or block.get("content") or "")
                    total_chars += len(txt)
                    if msg.get("role") == "user" and txt:
                        tail_text_parts.append(txt)
    tail = "\n".join(tail_text_parts[-2:])[-2000:]
    return total_chars, tail


def resolve_route(
    requested_model: str,
    cfg: GatewayConfig,
    *,
    explicit_effort: str | None = None,
    mega_think: bool = False,
    thinking_config: dict[str, Any] | None = None,
    messages: list[dict[str, Any]] | None = None,
    has_tools: bool = False,
) -> RouteDecision:
    """Resolve requested model + effort/thinking knobs into an upstream llama-server model."""
    base_raw, hash_variant = _parse_model_variant(requested_model)
    low = base_raw.lower()
    # Compatibility aliases are bare model names, never vendor-qualified identifiers.
    alias = low if "/" not in low else ""
    family = local_model_id(base_raw)
    if not is_supported_model(base_raw):
        raise UnknownModelError("Unknown local model. Choose Thread 1, Dabl 1, Fimno 1 or tavi-auto.")

    effort = (explicit_effort or hash_variant or "").strip().lower().replace("-", "_")
    if effort not in VALID_EFFORTS:
        effort = ""

    # Determine upstream model and default effort by alias or auto-router
    if family == FIMNO_ID:
        upstream = cfg.fimno_model
        default_effort = "high" if mega_think else "ultra_low"
        reason = "explicit_lem"
    elif family == DABL_ID:
        upstream = cfg.dabl_model
        default_effort = "over_ultra" if mega_think else "high"
        reason = "explicit_ion"
    elif family == THREAD_ID:
        upstream = cfg.thread_model
        default_effort = "over_ultra" if mega_think else "low"
        reason = "explicit_nam"
    elif "haiku" in alias or "mini" in alias or "flash" in alias:
        upstream = cfg.fimno_model
        default_effort = "ultra_low"
        reason = "alias_fast_lem"
    elif "opus" in alias or alias.startswith(("o1", "o3")) or "pro" in alias:
        upstream = cfg.dabl_model
        default_effort = "over_ultra" if mega_think else "high"
        reason = "alias_heavy_ion"
    elif "sonnet" in alias or "gpt-4" in alias or "gpt-5" in alias:
        upstream = cfg.fimno_model
        default_effort = "high"
        reason = "alias_balanced_lem"
    elif base_id(low) in AUTO_IDS:
        total_chars, tail = _extract_prompt_stats(messages)
        budget_req = int((thinking_config or {}).get("budget_tokens") or 0)
        is_heavy = (
            mega_think
            or effort in {"mega", "ultra", "over_ultra"}
            or budget_req >= 6000
            or total_chars >= 24_000
            or bool(_HEAVY_HINTS_RE.search(tail))
        )
        is_quick_chat = (
            not is_heavy
            and not has_tools
            and budget_req == 0
            and total_chars < 1_500
            and (base_id(low) in FAST_IDS or bool(_QUICK_CHAT_HINTS_RE.search(tail)))
        )
        if is_heavy:
            upstream = cfg.dabl_model
            default_effort = "high"
            reason = "auto_heavy_ion"
        elif is_quick_chat:
            upstream = cfg.fimno_model
            default_effort = "ultra_low"
            reason = "auto_quick_lem"
        else:
            upstream = cfg.fimno_model
            default_effort = "high" if (has_tools or total_chars >= 2000 or budget_req > 0) else "ultra_low"
            reason = "auto_tools_lem" if has_tools else "auto_fast_lem"
    else:
        # Pass-through for any custom GGUF model registered directly in llama-server
        upstream = base_raw
        default_effort = "high" if mega_think else "ultra_low"
        reason = "passthrough"

    if not is_supported_model(upstream):
        raise UnknownModelError("Configured local model is unavailable. Check the gateway model settings.")

    chosen_effort = effort or default_effort
    if mega_think and chosen_effort in {"ultra_low", "low", "advanced"}:
        chosen_effort = "over_ultra"

    reasoning_effort, budget = EFFORT_TO_REASONING[chosen_effort]

    # Honor explicit Anthropic `thinking` parameter when provided
    if isinstance(thinking_config, dict):
        t_type = str(thinking_config.get("type") or "").lower()
        if t_type == "disabled":
            chosen_effort = "ultra_low"
            reasoning_effort = "none"
            budget = 0
        elif t_type in {"enabled", "adaptive"}:
            req_budget = int(thinking_config.get("budget_tokens") or 0)
            if reasoning_effort == "none":
                reasoning_effort = "high"
                chosen_effort = "high"
            if req_budget > 0:
                budget = req_budget

    return RouteDecision(
        requested_model=requested_model,
        upstream_model=upstream,
        effort=chosen_effort,
        reasoning_effort=reasoning_effort,
        thinking_budget=budget,
        mega_think=mega_think,
        reason=reason,
    )


def build_model_catalog(cfg: GatewayConfig, upstream_ids: list[str] | None = None) -> list[dict[str, Any]]:
    """Advertise the current lineup once, even when both upstreams report their own tags."""
    entries: list[tuple[str, str]] = [
        # Keep provider IDs stable for clients that match owned_by against their configuration.
        *((mid, "xall-ai") for mid in CATALOG_NAMES),
        ("claude-sonnet-4-6", "xall-ai-compat"),
        ("claude-haiku-4-5", "xall-ai-compat"),
        ("claude-opus-4-6", "xall-ai-compat"),
    ]
    seen = {mid for mid, _ in entries}
    configured = {base_id(mid) for mid in (cfg.fimno_model, cfg.dabl_model, cfg.thread_model)}
    for uid in upstream_ids or []:
        base = base_id(uid)
        if uid in seen or base in configured or base in AUTO_IDS or local_model_id(uid) or not is_supported_model(uid):
            continue
        entries.append((uid, "xall-turbo"))
        seen.add(uid)
    return [
        {
            "id": mid,
            **({"name": CATALOG_NAMES[mid], "display_name": CATALOG_NAMES[mid]} if mid in CATALOG_NAMES else {}),
            "object": "model",
            "created": 1763500000,
            "owned_by": owner,
        }
        for mid, owner in entries
    ]
