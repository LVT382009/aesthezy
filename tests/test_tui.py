from __future__ import annotations

import asyncio
import json
from pathlib import Path

from textual.widgets import DataTable, Input, Markdown, Static, Switch, TabbedContent, TextArea

from aesthezy import cli, config, db
from aesthezy.retain import retain
from aesthezy.tui import AesthezyApp, ConfirmScreen, MainScreen, SetupScreen


def _env(monkeypatch, mock_server, tmp_path):
    monkeypatch.setenv("AESTHEZY_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("AESTHEZY_LLM_BASE_URL", mock_server.base_url)
    monkeypatch.setenv("AESTHEZY_LLM_MODEL", "mock-model")
    monkeypatch.setenv("AESTHEZY_LLM_API_KEY", "k")
    monkeypatch.setenv("AESTHEZY_DECISION_ENABLED", "0")


def _fake_models(monkeypatch, fake_embedder, fake_reranker):
    monkeypatch.setattr("aesthezy.retain.get_embedder", lambda: fake_embedder)
    monkeypatch.setattr("aesthezy.recall.get_embedder", lambda: fake_embedder)
    monkeypatch.setattr("aesthezy.recall.get_reranker", lambda: fake_reranker)
    monkeypatch.setattr("aesthezy.forget.get_embedder", lambda: fake_embedder)


async def _wait_for(pilot, predicate, timeout: float = 15.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("TUI condition not reached before timeout")
        await pilot.pause(0.05)


def test_tui_setup_creates_db_and_opens_main(tmp_path, monkeypatch, mock_server):
    _env(monkeypatch, mock_server, tmp_path)
    db_path = tmp_path / "tui.db"
    app = AesthezyApp(db_path, force_setup=True)

    async def run() -> None:
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            assert isinstance(app.screen, SetupScreen)
            assert app.screen.query_one("#setup_db_path", Input).value == str(db_path)
            await pilot.click("#setup_test")
            await _wait_for(
                pilot,
                lambda: "Kết nối OK" in str(app.screen.query_one("#setup_status", Static).render()),
            )
            assert not db_path.exists()
            await pilot.click("#setup_start")
            await _wait_for(pilot, lambda: isinstance(app.screen, MainScreen))
            await pilot.pause()
            assert db_path.exists()
            saved = json.loads((tmp_path / "home" / "config.json").read_text(encoding="utf-8"))
            assert saved["llm"]["model"] == "mock-model"
            assert saved["llm"]["base_url"] == mock_server.base_url
            if app.screen.memory is not None:
                app.screen.memory.close()

    asyncio.run(run())


def test_tui_audit_undo(tmp_path, monkeypatch, mock_server, fake_embedder, fake_reranker, fake_llm):
    _env(monkeypatch, mock_server, tmp_path)
    _fake_models(monkeypatch, fake_embedder, fake_reranker)
    db_path = tmp_path / "tui_undo.db"
    conn = db.init_db(db_path)
    fake_llm.override = {
        "summary": "User prefers dark mode.",
        "category": "preferences",
        "facts": [
            {
                "text": "User prefers dark mode.",
                "subject": "user",
                "predicate": "prefers",
                "object": "dark mode",
                "network": "opinion",
                "confidence": 0.9,
            }
        ],
        "entities": [],
    }
    retain(conn, [{"text": "I prefer dark mode."}], embedder=fake_embedder, llm=fake_llm)
    assert conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 1
    conn.close()
    app = AesthezyApp(db_path, force_setup=False)

    async def run() -> None:
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            assert isinstance(app.screen, MainScreen)
            screen = app.screen
            tabs = screen.query_one("#tabs", TabbedContent)
            tabs.active = "tab_audit"
            await pilot.pause()
            await pilot.click("#audit_undo")
            await pilot.pause()
            assert isinstance(app.screen, ConfirmScreen)
            await pilot.click("#confirm_yes")
            await _wait_for(
                pilot,
                lambda: "Đã hoàn tác" in str(screen.query_one("#audit_status", Static).render()),
            )
            assert screen.conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 0
            assert screen.conn.execute("SELECT count(*) FROM summaries").fetchone()[0] == 0
            if screen.memory is not None:
                screen.memory.close()

    asyncio.run(run())


def test_tui_retain_recall_pin_forget(tmp_path, monkeypatch, mock_server, fake_embedder, fake_reranker):
    _env(monkeypatch, mock_server, tmp_path)
    _fake_models(monkeypatch, fake_embedder, fake_reranker)
    db_path = tmp_path / "tui.db"
    conn = db.init_db(db_path)
    conn.close()
    app = AesthezyApp(db_path, force_setup=False)

    async def run() -> None:
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            assert isinstance(app.screen, MainScreen)
            screen = app.screen
            tabs = screen.query_one("#tabs", TabbedContent)

            tabs.active = "tab_remember"
            await pilot.pause()
            screen.query_one("#retain_text", TextArea).text = "I prefer dark mode and Python 3.12."
            await pilot.click("#retain_btn")
            await _wait_for(pilot, lambda: "Đã ghi nhớ" in str(screen.query_one("#retain_status", Static).render()))
            assert screen.conn.execute("SELECT count(*) FROM facts").fetchone()[0] == 2
            assert screen.conn.execute("SELECT count(*) FROM summaries").fetchone()[0] == 1

            tabs.active = "tab_audit"
            await pilot.pause()
            assert screen.query_one("#audit_table", DataTable).row_count > 0

            tabs.active = "tab_recall"
            screen.query_one("#recall_query", Input).focus()
            await pilot.pause()
            screen.query_one("#recall_query", Input).value = "dark mode"
            await pilot.click("#recall_btn")
            await _wait_for(
                pilot,
                lambda: any(
                    s in str(screen.query_one("#recall_status", Static).render())
                    for s in ("Tìm thấy", "Không đủ chắc", "Lỗi")
                ),
            )
            status = str(screen.query_one("#recall_status", Static).render())
            assert "Tìm thấy" in status, status
            await _wait_for(
                pilot,
                lambda: "dark mode" in screen.query_one("#recall_result", Markdown).source.lower(),
            )

            tabs.active = "tab_memories"
            screen.query_one("#mem_search", Input).focus()
            await pilot.pause()
            table = screen.query_one("#mem_table", DataTable)
            assert table.row_count == 3
            table.focus()
            table.move_cursor(row=0)
            await pilot.press("enter")
            await pilot.pause()
            assert screen.selected is not None
            kind, oid = screen.selected
            assert kind == "fact"

            await pilot.click("#mem_pin")
            await pilot.pause()
            assert screen.conn.execute("SELECT pinned FROM facts WHERE id=?", (oid,)).fetchone()[0] == 1
            await pilot.click("#mem_unpin")
            await pilot.pause()
            assert screen.conn.execute("SELECT pinned FROM facts WHERE id=?", (oid,)).fetchone()[0] == 0

            await pilot.click("#mem_forget")
            await pilot.pause()
            assert isinstance(app.screen, ConfirmScreen)
            await pilot.click("#confirm_yes")
            await _wait_for(pilot, lambda: screen.selected is None)
            await pilot.pause()
            assert screen.conn.execute("SELECT count(*) FROM facts WHERE id=?", (oid,)).fetchone()[0] == 0
            await _wait_for(pilot, lambda: "Đã xoá" in screen.query_one("#mem_detail", Markdown).source)

            screen.query_one("#mem_forget_query", Input).value = "dark mode"
            await pilot.click("#mem_forget_query_btn")
            await pilot.pause()
            assert isinstance(app.screen, ConfirmScreen)
            await pilot.click("#confirm_yes")
            await _wait_for(
                pilot,
                lambda: "Đã xoá theo query" in screen.query_one("#mem_detail", Markdown).source,
            )

            tabs.active = "tab_settings"
            screen.query_one("#set_base_url", Input).focus()
            await pilot.pause()
            screen.query_one("#set_model", Input).value = "mock-model-2"
            screen.query_one("#set_max_output_tokens", Input).value = "20000"
            screen.query_one("#set_review_updates", Switch).value = True
            screen.query_one("#set_update_min_confidence", Input).value = "0.8"
            screen.query_one("#set_decision_enabled", Switch).value = True
            screen.query_one("#set_decision_api_key", Input).value = "sk-decision-test"
            await pilot.click("#set_save")
            await pilot.pause()
            assert "Đã lưu cài đặt" in str(screen.query_one("#set_status", Static).render())
            assert screen.conn.execute(
                "SELECT value FROM settings WHERE key='llm.max_output_tokens'"
            ).fetchone()[0] == "20000"
            assert screen.conn.execute(
                "SELECT value FROM settings WHERE key='retain.review_updates'"
            ).fetchone()[0] == "true"
            assert screen.conn.execute(
                "SELECT value FROM settings WHERE key='retain.update_min_confidence'"
            ).fetchone()[0] == "0.8"
            saved = json.loads((tmp_path / "home" / "config.json").read_text(encoding="utf-8"))
            assert saved["llm"]["model"] == "mock-model-2"
            assert saved["decision"]["model"] == "respan/span-01-lite"
            assert saved["decision"]["base_url"] == "https://gen.pollinations.ai/v1"
            assert saved["decision"]["api_key"] == "sk-decision-test"
            assert saved["decision"]["enabled"] == "auto"

            await pilot.click("#set_reindex")
            await _wait_for(
                pilot,
                lambda: "Đã rebuild index" in str(screen.query_one("#set_status", Static).render()),
            )

            if screen.memory is not None:
                screen.memory.close()

    asyncio.run(run())


def test_tui_ingest_file(tmp_path, monkeypatch, mock_server, fake_embedder, fake_reranker):
    _env(monkeypatch, mock_server, tmp_path)
    _fake_models(monkeypatch, fake_embedder, fake_reranker)
    db_path = tmp_path / "tui.db"
    conn = db.init_db(db_path)
    conn.close()
    jsonl = tmp_path / "sessions.jsonl"
    jsonl.write_text(
        json.dumps({"session_id": "s1", "messages": ["I prefer dark mode."]}) + "\n",
        encoding="utf-8",
    )
    app = AesthezyApp(db_path, force_setup=False)

    async def run() -> None:
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            screen = app.screen
            tabs = screen.query_one("#tabs", TabbedContent)
            tabs.active = "tab_remember"
            await pilot.pause()
            screen.query_one("#retain_file", Input).value = str(jsonl)
            await pilot.click("#retain_file_btn")
            await _wait_for(
                pilot,
                lambda: "Đã ingest file" in str(screen.query_one("#retain_status", Static).render()),
            )
            assert screen.conn.execute("SELECT count(*) FROM summaries").fetchone()[0] == 1
            assert screen.conn.execute("SELECT count(*) FROM facts").fetchone()[0] >= 1
            if screen.memory is not None:
                screen.memory.close()

    asyncio.run(run())


def test_tui_status_handles_markup_like_error_text(tmp_path, monkeypatch, mock_server):
    _env(monkeypatch, mock_server, tmp_path)
    db_path = tmp_path / "tui.db"
    conn = db.init_db(db_path)
    conn.close()
    app = AesthezyApp(db_path, force_setup=False)
    error_text = (
        'Lỗi kết nối: LLM HTTP 403: {"errors":[{"message":"AiError: Model ... '
        '/:account/workers/plans\n(8e7d4591-91cb-40bf-9f7a-6ab92ea06469)","code":5035}],'
        '"success":false}[/]'
    )

    async def run() -> None:
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            screen = app.screen
            screen._set_status("#set_status", error_text, "#f85149")
            rendered = str(screen.query_one("#set_status", Static).render())
            assert "AiError" in rendered
            assert "/:account/workers/plans" in rendered
            if screen.memory is not None:
                screen.memory.close()

    asyncio.run(run())


def test_cli_no_args_launches_tui(tmp_path, monkeypatch):
    called = {}

    def fake_run_tui(path, force_setup=False, offline=False):
        called["path"] = Path(path)
        called["force_setup"] = force_setup
        called["offline"] = offline
        return 0

    monkeypatch.setattr("aesthezy.tui.run_tui", fake_run_tui)
    db_path = tmp_path / "cli.db"
    assert cli.main(["--db", str(db_path)]) == 0
    assert called == {"path": db_path, "force_setup": False, "offline": False}
    called.clear()
    assert cli.main(["--db", str(db_path), "tui", "--setup"]) == 0
    assert called == {"path": db_path, "force_setup": True, "offline": False}
