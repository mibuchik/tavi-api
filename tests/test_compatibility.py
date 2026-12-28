"""Upgrades must preserve local credentials, model tags, and launcher behavior."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tavi_api.cli import build_launch_spec, main
from tavi_api.config import load_config
from tavi_api.db import GatewayDB
from tavi_api.router import resolve_route


@pytest.fixture(autouse=True)
def isolated_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in tuple(os.environ):
        if name.startswith(("TAVI_API_", "XALL_API_")) or name in {"TAVI_CONFIG_CONTENT", "XALL_CONFIG_CONTENT"}:
            monkeypatch.delenv(name)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))


def test_new_installation_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAVI_API_THREAD_MODEL", "thread-1:latest")
    assert main(["init"]) == 0
    monkeypatch.delenv("TAVI_API_THREAD_MODEL")
    cfg = load_config()
    assert cfg.config_dir == tmp_path / "config" / "tavi-api"
    assert cfg.resolved_db_path() == tmp_path / "data" / "tavi-api" / "tavi_api.db"
    assert cfg.personal_key_path().read_text().startswith("tavi_sk_")
    assert json.loads(cfg.config_file_path().read_text())["thread_model"] == "thread-1:latest"
    assert resolve_route("Thread 1", cfg).upstream_model == "thread-1:latest"


def test_upgrade_preserves_key_and_database_until_rotation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "config" / "xall-api"
    config.mkdir(parents=True)
    database = tmp_path / "data" / "xall-api" / "xall_api.db"
    (config / "config.json").write_text(json.dumps({"nam_model": "existing-tag", "port": 9876}))
    with monkeypatch.context() as legacy:
        legacy.setattr("tavi_api.db.KEY_PREFIX", "xall_sk_")
        db = GatewayDB(database)
        try:
            key, _ = db.create_key("personal-local")
        finally:
            db.close()
    (config / "personal.key").write_text(key)

    cfg = load_config()
    assert cfg.port == 9876
    assert cfg.resolved_db_path() == database
    assert resolve_route("thread-1", cfg).upstream_model == "existing-tag"
    assert main(["init"]) == 0
    assert cfg.personal_key_path().read_text() == key
    db = GatewayDB(database)
    try:
        assert db.verify_key(key) is not None
        assert main(["init", "--rotate-key"]) == 0
        replacement = cfg.personal_key_path().read_text().strip()
        assert replacement.startswith("tavi_sk_")
        assert db.verify_key(replacement) is not None
        assert db.verify_key(key) is None
    finally:
        db.close()
    assert not (tmp_path / "data" / "tavi-api").exists()


def test_environment_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XALL_API_PORT", "9800")
    monkeypatch.setenv("XALL_API_ION_UPSTREAM_URL", "http://old.test/")
    monkeypatch.setenv("XALL_API_NAM_MODEL", "old-thread")
    cfg = load_config()
    assert (cfg.port, cfg.secondary_upstream_url, cfg.thread_model) == (9800, "http://old.test", "old-thread")
    monkeypatch.setenv("TAVI_API_PORT", "9801")
    monkeypatch.setenv("TAVI_API_SECONDARY_UPSTREAM_URL", "http://secondary.test/")
    monkeypatch.setenv("TAVI_API_NAM_MODEL", "transitional-thread")
    monkeypatch.setenv("TAVI_API_THREAD_MODEL", "new-thread")
    monkeypatch.setenv("TAVI_API_DABL_MODEL", "new-dabl")
    monkeypatch.setenv("TAVI_API_FIMNO_MODEL", "new-fimno")
    cfg = load_config()
    assert cfg.port == 9801 and cfg.secondary_upstream_url == "http://secondary.test"
    assert [resolve_route(name, cfg).upstream_model for name in ("thread-1", "dabl-1", "fimno-1")] == [
        "new-thread", "new-dabl", "new-fimno",
    ]


def test_legacy_launcher_fallback_and_dry_run(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("XALL_CONFIG_CONTENT", '{"theme":"private-theme"}')
    monkeypatch.setattr("tavi_api.cli.shutil.which", lambda name: "xall" if name == "xall" else None)
    argv, env = build_launch_spec(load_config(), "xall-code", key="example", model="thread-1")
    assert argv == ["xall", "--standalone"]
    assert env["XALL_API_KEY"] == "example"
    config = json.loads(env["XALL_CONFIG_CONTENT"])
    assert config["theme"] == "private-theme"
    assert config["model"] == "xall-api/xallbi-nam"
    assert main(["launch", "xall-code", "--model", "thread-1", "--dry-run"]) == 0
    dry_run = capsys.readouterr().out
    assert "private-theme" not in dry_run
    assert json.loads(dry_run)["env"]["XALL_CONFIG_CONTENT"] == "<redacted>"
