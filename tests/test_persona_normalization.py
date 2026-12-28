from __future__ import annotations

from tavi_api.app import _normalize_model_persona


def test_rewrites_legacy_lem_persona_for_each_current_model() -> None:
    stale_lem_sys = (
        "Ты — XaLLmi LeM (9B), автономный ИИ-инженер по коду, архитектуре и интерфейсам от компании XaLL AI.\n"
        "На вопросы о том, кто ты, какая модель и кто тебя создал, отвечай прямо и уверенно: ты XaLLmi LeM (9B параметров).\n"
        "Стиль: отвечай плотно.\n\nProject context: keep strict TypeScript."
    )
    for model, expected in [
        ("xallbi-nam:latest", "Thread 1 (73B)"),
        ("xallbi-ion:latest", "Dabl 1"),
        ("xallmi-lem:latest", "Fimno 1 (9B)"),
    ]:
        out = _normalize_model_persona(
            {"model": model, "messages": [{"role": "system", "content": stale_lem_sys}, {"role": "user", "content": "привет"}]}
        )
        sys_txt = out["messages"][0]["content"]
        assert expected in sys_txt
        assert sys_txt.startswith("Ты — Tavi, ИИ-ассистент компании Aperfold.")
        assert "XaLLmi LeM" not in sys_txt
        assert "Project context: keep strict TypeScript." in sys_txt


def test_preserves_matching_and_custom_non_tavi_system_prompts() -> None:
    custom = {"model": "xallbi-nam:latest", "messages": [{"role": "system", "content": "Reply in JSON only."}]}
    assert _normalize_model_persona(custom) is custom


def test_rewrites_only_recognized_model_headers_and_exact_model_ids() -> None:
    msg = {"role": "system", "content": "Ты — Thread 1 (73B), от XaLL AI.\nСравни результат с Dabl 1."}
    stale = {"model": "dabl-1", "messages": [msg]}
    fixed = _normalize_model_persona(stale)
    assert fixed["messages"][0]["content"].startswith("Ты — Tavi, ИИ-ассистент компании Aperfold. Текущая модель — Dabl 1")
    assert "Сравни результат с Dabl 1." in fixed["messages"][0]["content"]
    assert _normalize_model_persona(fixed) is fixed
    vendor = {"model": "vendor/xallbi-nam", "messages": [msg]}
    assert _normalize_model_persona(vendor) is vendor
    other = {"model": "dabl-1", "messages": [{"role": "system", "content": "Ты — Thread 10."}]}
    assert _normalize_model_persona(other) is other
    custom = {"model": "dabl-1", "messages": [{"role": "system", "content": "Ты — Tavi, веди диалог на русском."}]}
    assert _normalize_model_persona(custom) is custom
    switched = _normalize_model_persona({**fixed, "model": "fimno-1"})
    assert "Текущая модель — Fimno 1" in switched["messages"][0]["content"]


def test_tavi_code_auto_displays_routed_model_but_preserves_requested_id() -> None:
    runtime = (
        "# Runtime Identity\n- Product: Tavi Code by Aperfold\n- Assistant: Tavi\n"
        "- Model: xall-auto\n- Provider ID: tavi-api\n- Model ID: xall-auto"
    )
    payload = {"model": "xallbi-ion:latest", "messages": [{"role": "system", "content": runtime}]}
    rendered = _normalize_model_persona(payload)
    assert rendered["messages"][0]["content"] == runtime.replace("- Model: xall-auto", "- Model: Dabl 1")
    custom = {"model": "xallbi-ion:latest", "messages": [{"role": "system", "content": "- Model: xall-auto"}]}
    assert _normalize_model_persona(custom) is custom
