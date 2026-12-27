"""Aesthezy TUI — guided, no-command memory workspace (Textual)."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from rich.markup import escape
from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Grid, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Input,
    Label,
    Markdown,
    Select,
    Static,
    Switch,
    TabbedContent,
    TabPane,
    TextArea,
)

from . import Memory, config, db, doctor, index, undo as undo_mod
from .embed import build_embedder, get_embedder
from .forget import forget as forget_memory
from .llm import LLMClient
from .recall import recall
from .retain import ingest_file, retain


def _file_llm() -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = config.load_file_config()
    llm = cfg.get("llm") if isinstance(cfg.get("llm"), dict) else {}
    return cfg, dict(llm)


def _prefill_llm() -> tuple[str, str, bool]:
    _, llm = _file_llm()
    base = os.environ.get("AESTHEZY_LLM_BASE_URL") or str(llm.get("base_url") or "")
    model = os.environ.get("AESTHEZY_LLM_MODEL") or str(llm.get("model") or "")
    has_key = bool(
        os.environ.get("AESTHEZY_LLM_API_KEY")
        or str(llm.get("api_key") or "").strip()
    )
    return base, model, has_key


def _resolve_key(input_key: str) -> str:
    if input_key.strip():
        return input_key.strip()
    env = os.environ.get("AESTHEZY_LLM_API_KEY", "").strip()
    if env:
        return env
    _, llm = _file_llm()
    return str(llm.get("api_key") or "").strip()


def _llm_cfg(
    base_url: str,
    model: str,
    api_key: str,
    stream: bool = True,
    max_output_tokens: int = 16384,
) -> dict[str, Any]:
    base = base_url.strip().rstrip("/")
    model = model.strip()
    return {
        "base_url": base,
        "model": model,
        "api_key": api_key,
        "configured": bool(base and model),
        "enabled": bool(base and model),
        "offline": False,
        "temperature": 0.0,
        "max_output_tokens": max_output_tokens,
        "max_input_tokens": 6000,
        "stream": stream,
        "thinking": "auto",
        "timeout_s": 90,
        "max_calls_per_day": 500,
        "batch_messages": 20,
    }


def _save_llm_config(base_url: str, model: str, api_key: str) -> None:
    cfg, llm = _file_llm()
    llm["base_url"] = base_url.strip().rstrip("/")
    llm["model"] = model.strip()
    if api_key.strip():
        llm["api_key"] = api_key.strip()
    cfg["llm"] = llm
    config.save_file_config(cfg)


def _load_decision_config() -> dict[str, Any]:
    cfg = config.load_file_config()
    return dict(cfg.get("decision")) if isinstance(cfg.get("decision"), dict) else {}


def _decision_key_set(dec: dict[str, Any] | None = None) -> bool:
    dec = dec if dec is not None else _load_decision_config()
    return bool(os.environ.get("AESTHEZY_DECISION_API_KEY") or str(dec.get("api_key") or "").strip())


def _save_decision_config(enabled: bool, api_key: str) -> None:
    cfg = config.load_file_config()
    dec = dict(cfg.get("decision")) if isinstance(cfg.get("decision"), dict) else {}
    dec["enabled"] = "auto" if enabled else "false"
    dec["base_url"] = config.DECISION_BASE_URL
    dec["model"] = config.DECISION_MODEL
    if api_key.strip():
        dec["api_key"] = api_key.strip()
    cfg["decision"] = dec
    config.save_file_config(cfg)


def _load_embedding_config() -> dict[str, Any]:
    cfg = config.load_file_config()
    return dict(cfg.get("embedding")) if isinstance(cfg.get("embedding"), dict) else {}


def _embedding_key_set(emb: dict[str, Any] | None = None) -> bool:
    emb = emb if emb is not None else _load_embedding_config()
    return bool(os.environ.get("AESTHEZY_EMBEDDING_API_KEY") or str(emb.get("api_key") or "").strip())


def _save_embedding_config(provider: str, api_key: str) -> None:
    cfg = config.load_file_config()
    emb = dict(cfg.get("embedding")) if isinstance(cfg.get("embedding"), dict) else {}
    emb["provider"] = "remote" if str(provider).strip().lower() == "remote" else "local"
    if api_key.strip():
        emb["api_key"] = api_key.strip()
    cfg["embedding"] = emb
    config.save_file_config(cfg)


def _llm_configured_for(path: Path) -> bool:
    try:
        conn = db.connect(path)
        try:
            cfg = config.resolve_llm_config(conn, offline=False)
            return bool(cfg.get("configured"))
        finally:
            conn.close()
    except Exception:
        return False


def _worker_retain(db_path: Path, text: str, defaults: dict[str, Any], offline: bool) -> dict[str, Any]:
    conn = db.connect(db_path)
    try:
        return retain(conn, text, defaults=defaults, offline=offline or None)
    finally:
        conn.close()


def _worker_ingest(db_path: Path, path: str, offline: bool) -> dict[str, Any]:
    conn = db.connect(db_path)
    try:
        return ingest_file(conn, path, offline=offline or None)
    finally:
        conn.close()


def _worker_recall(db_path: Path, query: str, category: str | None, offline: bool) -> dict[str, Any]:
    conn = db.connect(db_path)
    try:
        return recall(conn, query, category=category, offline=offline or None)
    finally:
        conn.close()


def _worker_forget(db_path: Path, kind: str, oid: int) -> dict[str, Any]:
    conn = db.connect(db_path)
    try:
        if kind == "fact":
            return forget_memory(conn, db_path, fact_id=oid)
        return forget_memory(conn, db_path, summary_id=oid)
    finally:
        conn.close()


def _worker_forget_query(db_path: Path, query: str) -> dict[str, Any]:
    conn = db.connect(db_path)
    try:
        return forget_memory(conn, db_path, query=query)
    finally:
        conn.close()


def _worker_ping(cfg: dict[str, Any]) -> dict[str, Any]:
    conn = db.init_db(":memory:")
    try:
        return LLMClient(conn, cfg=cfg).ping()
    finally:
        conn.close()


def _worker_reindex(db_path: Path) -> dict[str, Any]:
    conn = db.connect(db_path)
    try:
        with conn:
            embedder = get_embedder(conn)
            if index.needs_reembed(conn, embedder.model_id):
                res = index.reembed(conn, embedder=embedder)
                model_id = str(res.get("model") or embedder.model_id)
            else:
                model_id = str(embedder.model_id)
                res = index.rebuild(conn, model_id=model_id)
            facts_total = int(conn.execute("SELECT count(*) FROM facts").fetchone()[0])
            summaries_total = int(conn.execute("SELECT count(*) FROM summaries").fetchone()[0])
            if facts_total + summaries_total > 0:
                cov = index.embedding_coverage(conn, model_id).get(model_id) or {}
                vc = index.counts(conn)
                if not cov.get("full") or int(vc["vec_facts_fast"]) < facts_total or int(vc["vec_summaries_fast"]) < summaries_total:
                    raise RuntimeError(
                        f"no/partial embeddings for model {model_id}; run: aesthezy reindex --reembed"
                    )
        return res
    finally:
        conn.close()


def _worker_reembed(db_path: Path) -> dict[str, Any]:
    conn = db.connect(db_path)
    try:
        res = index.reembed(conn)
        conn.commit()
        return res
    finally:
        conn.close()


def _worker_ping_embedding(provider: str, api_key: str) -> dict[str, Any]:
    cfg = {
        "provider": provider,
        "api_key": api_key,
        "base_url": config.EMBEDDING_REMOTE_BASE_URL,
        "model": config.EMBEDDING_REMOTE_MODEL,
        "dim": config.EMBEDDING_REMOTE_DIM,
        "timeout_s": 60.0,
        "offline": False,
    }
    embedder = build_embedder(cfg)
    vec = embedder.encode_query(["ping"])[0] if hasattr(embedder, "encode_query") else embedder.encode(["ping"])[0]
    return {"model": embedder.model_id, "dim": int(len(vec))}


def _worker_undo(db_path: Path) -> dict[str, Any]:
    conn = db.connect(db_path)
    try:
        return undo_mod.undo_last(conn)
    finally:
        conn.close()


class ConfirmScreen(ModalScreen[bool]):
    BINDINGS = [Binding("escape", "cancel", "Huỷ")]

    def __init__(self, message: str, confirm_label: str = "Xoá thật", confirm_variant: str = "error") -> None:
        super().__init__()
        self.message = message
        self.confirm_label = confirm_label
        self.confirm_variant = confirm_variant

    def compose(self) -> ComposeResult:
        with Container(id="confirm_card"):
            yield Static(self.message, id="confirm_msg")
            with Horizontal(classes="button_row"):
                yield Button("Huỷ", id="confirm_no", variant="default")
                yield Button(self.confirm_label, id="confirm_yes", variant=self.confirm_variant)

    @on(Button.Pressed, "#confirm_no")
    def _no(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#confirm_yes")
    def _yes(self) -> None:
        self.dismiss(True)

    def action_cancel(self) -> None:
        self.dismiss(False)


class SetupScreen(Screen):
    BINDINGS = [Binding("ctrl+q", "quit", "Thoát")]

    def __init__(self, db_path: Path, offline: bool = False) -> None:
        super().__init__()
        self.db_path = Path(db_path)
        self.offline = offline
        self._busy = False

    def compose(self) -> ComposeResult:
        base, model, has_key = _prefill_llm()
        key_placeholder = "đã lưu — để trống để giữ" if has_key else "sk-... (có thể để trống nếu local)"
        with VerticalScroll(id="setup_scroll"):
            yield Static("AESTHEZY", id="setup_brand")
            yield Static("Trí nhớ local-first trong một tệp SQLite", id="setup_tagline")
            with Container(id="setup_card"):
                yield Static("Bắt đầu", classes="card_title")
                yield Static("1 · Nơi lưu memory", classes="step_label")
                yield Label("Đường dẫn database", classes="field_label")
                yield Input(value=str(self.db_path), id="setup_db_path", placeholder="aesthezy.db")
                yield Static("2 · Kết nối LLM (bắt buộc để ghi nhớ)", classes="step_label")
                yield Label("Base URL (OpenAI-compatible)", classes="field_label")
                yield Input(value=base, id="setup_base_url", placeholder="https://.../v1")
                yield Label("Model", classes="field_label")
                yield Input(value=model, id="setup_model", placeholder="kilo-auto/free")
                yield Label("API key", classes="field_label")
                yield Input(password=True, id="setup_api_key", placeholder=key_placeholder)
                yield Static("3 · Sẵn sàng", classes="step_label")
                yield Static(
                    "Aesthezy sẽ tạo DB nếu chưa có, lưu cấu hình vào ~/.aesthezy/config.json và mở bảng điều khiển.",
                    classes="hint",
                )
                with Horizontal(classes="button_row"):
                    yield Button("Kiểm tra kết nối", id="setup_test", variant="default")
                    yield Button("Bắt đầu", id="setup_start", variant="primary")
                yield Static("", id="setup_status")
            yield Static("Ctrl+Q để thoát", classes="footer_hint")

    def _values(self) -> tuple[str, str, str, str]:
        return (
            self.query_one("#setup_db_path", Input).value.strip(),
            self.query_one("#setup_base_url", Input).value.strip(),
            self.query_one("#setup_model", Input).value.strip(),
            self.query_one("#setup_api_key", Input).value.strip(),
        )

    def _status(self, text: str, color: str = "#9aa7b4") -> None:
        self.query_one("#setup_status", Static).update(Text(text, style=color))

    @on(Button.Pressed, "#setup_test")
    async def _test(self) -> None:
        if self._busy:
            return
        db_path, base, model, key = self._values()
        if not base or not model:
            self._status("Cần nhập Base URL và Model.", "#f0c674")
            return
        self._busy = True
        button = self.query_one("#setup_test", Button)
        button.disabled = True
        self._status("Đang kiểm tra kết nối LLM…", "#58a6ff")
        try:
            cfg = _llm_cfg(base, model, _resolve_key(key))
            res = await asyncio.to_thread(_worker_ping, cfg)
            self._status(f"Kết nối OK — model trả lời: {str(res)[:120]}", "#3fb950")
        except Exception as exc:
            self._status(f"Lỗi kết nối: {exc}", "#f85149")
        finally:
            self._busy = False
            button.disabled = False

    @on(Button.Pressed, "#setup_start")
    async def _start(self) -> None:
        if self._busy:
            return
        db_path, base, model, key = self._values()
        if not db_path:
            self._status("Cần nhập đường dẫn database.", "#f0c674")
            return
        if not base or not model:
            self._status("Cần nhập Base URL và Model để ghi nhớ.", "#f0c674")
            return
        self._busy = True
        for bid in ("#setup_test", "#setup_start"):
            self.query_one(bid, Button).disabled = True
        self._status("Đang tạo database và lưu cấu hình…", "#58a6ff")
        try:
            def work() -> Path:
                p = Path(db_path).expanduser()
                p.parent.mkdir(parents=True, exist_ok=True)
                conn = db.init_db(p)
                conn.close()
                _save_llm_config(base, model, key)
                return p

            path = await asyncio.to_thread(work)
            self.app.open_main(path)
        except Exception as exc:
            self._status(f"Lỗi: {exc}", "#f85149")
        finally:
            self._busy = False
            for bid in ("#setup_test", "#setup_start"):
                try:
                    self.query_one(bid, Button).disabled = False
                except Exception:
                    pass

    def action_quit(self) -> None:
        self.app.exit()


class MainScreen(Screen):
    BINDINGS = [
        Binding("ctrl+q", "quit", "Thoát"),
        Binding("ctrl+r", "refresh", "Làm mới"),
    ]

    def __init__(self, db_path: Path, offline: bool = False) -> None:
        super().__init__()
        self.db_path = Path(db_path)
        self.offline = offline
        self.memory: Memory | None = None
        self.conn = None
        self.selected: tuple[str, int] | None = None
        self._busy = False

    def compose(self) -> ComposeResult:
        with Vertical(id="main_root"):
            with Horizontal(id="topbar"):
                yield Static("AESTHEZY", id="brand")
                yield Static("", id="top_status")
            with TabbedContent(id="tabs"):
                with TabPane("Tổng quan", id="tab_home"):
                    with VerticalScroll(id="home_scroll"):
                        with Horizontal(id="stat_row"):
                            yield Static("", id="stat_facts", classes="stat_card")
                            yield Static("", id="stat_summaries", classes="stat_card")
                            yield Static("", id="stat_sources", classes="stat_card")
                            yield Static("", id="stat_review", classes="stat_card")
                        yield Static("Ký ức gần đây", classes="section_heading")
                        yield Markdown("", id="home_recent")
                        with Horizontal(classes="button_row"):
                            yield Button("Ghi nhớ điều mới", id="home_go_remember", variant="primary")
                            yield Button("Hỏi lại ký ức", id="home_go_recall", variant="default")
                            yield Button("Xem tất cả ký ức", id="home_go_memories", variant="default")
                with TabPane("Ghi nhớ", id="tab_remember"):
                    with VerticalScroll(id="remember_scroll"):
                        yield Static("Ghi nhớ", classes="page_title")
                        yield Static(
                            "Nhập tin nhắn / ghi chú. Aesthezy nén trích xuất, kiểm chứng quote và lưu vào SQLite — không lưu raw.",
                            classes="hint",
                        )
                        yield TextArea(id="retain_text")
                        with Horizontal(classes="form_row"):
                            yield Input(placeholder="session (tuỳ chọn)", id="retain_session")
                            yield Input(placeholder="actor (mặc định: user)", id="retain_actor")
                            yield Select(
                                [("trusted", "trusted"), ("untrusted", "untrusted")],
                                value="trusted",
                                id="retain_trust",
                                allow_blank=False,
                            )
                        with Horizontal(classes="form_row"):
                            yield Input(placeholder="hoặc đường dẫn file JSONL để ingest…", id="retain_file")
                            yield Button("Ingest file", id="retain_file_btn", variant="default")
                        with Horizontal(classes="button_row"):
                            yield Button("Ghi nhớ", id="retain_btn", variant="primary")
                            yield Button("Xoá nội dung", id="retain_clear", variant="default")
                        yield Static("", id="retain_status")
                        yield Markdown("", id="retain_result")
                with TabPane("Nhớ lại", id="tab_recall"):
                    with VerticalScroll(id="recall_scroll"):
                        yield Static("Nhớ lại", classes="page_title")
                        yield Static(
                            "Hỏi bằng ngôn ngữ tự nhiên. Aesthezy trả gói bằng chứng có citation; nếu không đủ chắc sẽ nói “Tôi không nhớ”.",
                            classes="hint",
                        )
                        with Horizontal(classes="form_row"):
                            yield Input(placeholder="Bạn muốn hỏi gì?", id="recall_query")
                            yield Select(
                                [("Tất cả", "all")] + [(c, c) for c in config.DEFAULT_CATEGORIES],
                                value="all",
                                id="recall_category",
                                allow_blank=False,
                            )
                        with Horizontal(classes="button_row"):
                            yield Button("Tìm", id="recall_btn", variant="primary")
                            yield Button("Xoá", id="recall_clear", variant="default")
                        yield Static("", id="recall_status")
                        yield Markdown("", id="recall_result")
                with TabPane("Ký ức", id="tab_memories"):
                    with Vertical(id="memories_root"):
                        yield Static("Ký ức", classes="page_title")
                        with Horizontal(classes="form_row"):
                            yield Input(placeholder="Tìm trong ký ức…", id="mem_search")
                            yield Select(
                                [
                                    ("Tất cả", "all"),
                                    ("Fact", "fact"),
                                    ("Summary", "summary"),
                                    ("Quarantined", "quarantined"),
                                    ("Chờ duyệt", "pending"),
                                ],
                                value="all",
                                id="mem_filter",
                                allow_blank=False,
                            )
                            yield Button("Làm mới", id="mem_refresh", variant="default")
                        with Horizontal(classes="form_row"):
                            yield Input(placeholder="Forget theo query (ví dụ: ERR_42 retain.py)…", id="mem_forget_query")
                            yield Button("Forget query", id="mem_forget_query_btn", variant="error")
                        with Horizontal(id="mem_split"):
                            with Vertical(id="mem_table_wrap"):
                                yield DataTable(id="mem_table", cursor_type="row")
                            with VerticalScroll(id="mem_detail_wrap"):
                                yield Markdown("", id="mem_detail")
                                with Grid(classes="detail_actions"):
                                    yield Button("Pin", id="mem_pin", variant="default", disabled=True)
                                    yield Button("Unpin", id="mem_unpin", variant="default", disabled=True)
                                    yield Button("Approve", id="mem_approve", variant="success", disabled=True)
                                    yield Button("Reject", id="mem_reject", variant="warning", disabled=True)
                                    yield Button("Forget", id="mem_forget", variant="error", disabled=True)
                with TabPane("Lịch sử", id="tab_audit"):
                    with Vertical(id="audit_root"):
                        yield Static("Lịch sử hoạt động", classes="page_title")
                        with Horizontal(classes="form_row"):
                            yield Button("Làm mới", id="audit_refresh", variant="default")
                            yield Button("Hoàn tác lần ghi cuối", id="audit_undo", variant="warning")
                        yield Static("", id="audit_status")
                        yield DataTable(id="audit_table", cursor_type="row")
                with TabPane("Cài đặt", id="tab_settings"):
                    with VerticalScroll(id="settings_scroll"):
                        yield Static("Cài đặt", classes="page_title")
                        yield Static("", id="set_db_info", classes="hint")
                        yield Static(
                            "Cấu hình LLM lưu vào ~/.aesthezy/config.json; biến môi trường AESTHEZY_LLM_* sẽ ưu tiên hơn.",
                            classes="hint",
                        )
                        yield Static("LLM", classes="section_heading")
                        yield Label("Base URL", classes="field_label")
                        yield Input(id="set_base_url")
                        yield Label("Model", classes="field_label")
                        yield Input(id="set_model")
                        yield Label("API key", classes="field_label")
                        yield Input(password=True, id="set_api_key", placeholder="để trống để giữ key hiện tại")
                        with Horizontal(classes="form_row"):
                            yield Switch(value=True, id="set_preflight")
                            yield Label("Preflight ping", classes="switch_label")
                            yield Switch(value=True, id="set_stream")
                            yield Label("Streaming (SSE)", classes="switch_label")
                            yield Label("Max output tokens", classes="field_label")
                            yield Input(id="set_max_output_tokens", value="16384")
                        yield Static("Embedding model", classes="section_heading")
                        yield Static(
                            "Local: blink-multilingual (offline, không cần key) · API: cohere/embed-v4.0 qua Pollinations (chỉ cần API key).",
                            classes="hint",
                        )
                        yield Label("Chọn embedding model", classes="field_label")
                        yield Select(
                            [
                                ("Local — blink-multilingual (offline)", "local"),
                                ("API — cohere/embed-v4.0 (Pollinations)", "remote"),
                            ],
                            value="local",
                            id="set_embedding_provider",
                            allow_blank=False,
                        )
                        yield Label("API key cho embedding API (để trống để giữ key hiện tại)", classes="field_label")
                        yield Input(password=True, id="set_embedding_api_key", placeholder="sk-...")
                        yield Static("", id="set_embedding_info", classes="hint")
                        yield Static("Decision model — Respan Span-01 Lite (Pollinations)", classes="section_heading")
                        yield Static(
                            "Model cố định: respan/span-01-lite · Base URL: https://gen.pollinations.ai/v1 · chỉ cần API key.",
                            classes="hint",
                        )
                        with Horizontal(classes="form_row"):
                            yield Switch(value=True, id="set_decision_enabled")
                            yield Label("Bật decision model (yes/no judge ở recall)", classes="switch_label")
                        yield Label("Pollinations API key (để trống để giữ key hiện tại)", classes="field_label")
                        yield Input(password=True, id="set_decision_api_key", placeholder="sk-...")
                        yield Static("", id="set_decision_info", classes="hint")
                        yield Markdown("", id="set_doctor_out")
                    yield Static("", id="set_status")
                    with Horizontal(classes="button_row"):
                        yield Button("Lưu cài đặt", id="set_save", variant="primary")
                        yield Button("Kiểm tra LLM", id="set_test", variant="default")
                        yield Button("Kiểm tra embedding", id="set_test_embedding", variant="default")
                        yield Button("Chạy doctor", id="set_doctor", variant="default")
                        yield Button("Rebuild index", id="set_reindex", variant="default")
            yield Footer()

    def on_mount(self) -> None:
        self.memory = Memory(self.db_path, offline=self.offline)
        self.conn = self.memory.conn
        table = self.query_one("#mem_table", DataTable)
        table.add_column("ID", width=4)
        table.add_column("Loại", width=7)
        table.add_column("Nội dung", width=27)
        table.add_column("Category", width=11)
        table.add_column("Trust", width=7)
        table.add_column("Status", width=8)
        audit_table = self.query_one("#audit_table", DataTable)
        audit_table.add_column("Thời gian", width=20)
        audit_table.add_column("Action", width=14)
        audit_table.add_column("Target", width=16)
        audit_table.add_column("Detail", width=60)
        self._load_settings()
        self._refresh_all()

    def on_unmount(self) -> None:
        if self.memory is not None:
            try:
                self.memory.close()
            except Exception:
                pass

    def _set_status(self, widget_id: str, text: str, color: str = "#9aa7b4") -> None:
        self.query_one(widget_id, Static).update(Text(text, style=color))

    def _set_detail(self, text: str) -> None:
        self.query_one("#mem_detail", Markdown).update(text)

    def _refresh_all(self) -> None:
        if self.conn is None:
            return
        self._refresh_top()
        self._refresh_home()
        self._refresh_memories()
        self._refresh_audit()

    def _refresh_top(self) -> None:
        conn = self.conn
        facts = conn.execute("SELECT count(*) FROM facts WHERE status='active'").fetchone()[0]
        summaries = conn.execute("SELECT count(*) FROM summaries WHERE status='active'").fetchone()[0]
        pending = conn.execute("SELECT count(*) FROM pending_reviews WHERE status='pending'").fetchone()[0]
        cfg = config.resolve_llm_config(conn, offline=self.offline)
        model = cfg.get("model") or "chưa cấu hình"
        self.query_one("#top_status", Static).update(
            f"[#9aa7b4]DB:[/] [#e6edf3]{escape(self.db_path.name)}[/]  "
            f"[#9aa7b4]·[/] [#e6edf3]{facts}[/] facts  "
            f"[#9aa7b4]·[/] [#e6edf3]{summaries}[/] summaries  "
            f"[#9aa7b4]·[/] [#f0c674]{pending}[/] chờ duyệt  "
            f"[#9aa7b4]· LLM:[/] [#58a6ff]{escape(str(model))}[/]"
        )

    def _refresh_home(self) -> None:
        conn = self.conn
        facts = conn.execute("SELECT count(*) FROM facts WHERE status='active'").fetchone()[0]
        summaries = conn.execute("SELECT count(*) FROM summaries WHERE status='active'").fetchone()[0]
        sources = conn.execute("SELECT count(*) FROM sources").fetchone()[0]
        review = conn.execute(
            "SELECT (SELECT count(*) FROM facts WHERE status='quarantined' OR trust='quarantined') + "
            "(SELECT count(*) FROM summaries WHERE status='quarantined' OR trust='quarantined')"
        ).fetchone()[0]
        self.query_one("#stat_facts", Static).update(f"[b #58a6ff]{facts}[/]\n[#9aa7b4]Facts đang hoạt động[/]")
        self.query_one("#stat_summaries", Static).update(f"[b #3fb950]{summaries}[/]\n[#9aa7b4]Summaries[/]")
        self.query_one("#stat_sources", Static).update(f"[b #bc8cff]{sources}[/]\n[#9aa7b4]Nguồn đã ghi[/]")
        self.query_one("#stat_review", Static).update(f"[b #f0c674]{review}[/]\n[#9aa7b4]Chờ review[/]")
        rows = conn.execute(
            "SELECT id, text, category, trust, status FROM facts ORDER BY id DESC LIMIT 8"
        ).fetchall()
        if not rows:
            recent = "_Chưa có ký ức nào. Hãy bắt đầu ở tab **Ghi nhớ**._"
        else:
            lines = []
            for r in rows:
                lines.append(f"- `fact:{r['id']}` · `{r['category']}` · {r['trust']} — {r['text']}")
            recent = "\n".join(lines)
        self.query_one("#home_recent", Markdown).update(recent)

    def _refresh_memories(self) -> None:
        if self.conn is None:
            return
        table = self.query_one("#mem_table", DataTable)
        search = self.query_one("#mem_search", Input).value.strip()
        filt = self.query_one("#mem_filter", Select).value
        rows: list[tuple[str, int, str, str, str, str]] = []
        like = f"%{search}%"
        if filt == "pending":
            q = (
                "SELECT f.id, f.text, f.category, f.trust, f.status FROM pending_reviews p "
                "JOIN facts f ON f.id = p.fact_id WHERE p.status='pending' AND f.text LIKE ? ORDER BY p.id DESC LIMIT 200"
            )
            for r in self.conn.execute(q, (like,)):
                rows.append(("fact", int(r["id"]), str(r["text"]), str(r["category"]), str(r["trust"]), str(r["status"])))
            q = (
                "SELECT s.id, s.text, s.category, s.trust, s.status FROM pending_reviews p "
                "JOIN summaries s ON s.id = p.summary_id WHERE p.status='pending' AND s.text LIKE ? ORDER BY p.id DESC LIMIT 200"
            )
            for r in self.conn.execute(q, (like,)):
                rows.append(("summary", int(r["id"]), str(r["text"]), str(r["category"]), str(r["trust"]), str(r["status"])))
        if filt in ("all", "fact", "quarantined"):
            if filt == "quarantined":
                q = (
                    "SELECT id, text, category, trust, status FROM facts "
                    "WHERE (status='quarantined' OR trust='quarantined') AND text LIKE ? ORDER BY id DESC LIMIT 200"
                )
            else:
                q = "SELECT id, text, category, trust, status FROM facts WHERE text LIKE ? ORDER BY id DESC LIMIT 200"
            for r in self.conn.execute(q, (like,)):
                rows.append(("fact", int(r["id"]), str(r["text"]), str(r["category"]), str(r["trust"]), str(r["status"])))
        if filt in ("all", "summary", "quarantined"):
            if filt == "quarantined":
                q = (
                    "SELECT id, text, category, trust, status FROM summaries "
                    "WHERE (status='quarantined' OR trust='quarantined') AND text LIKE ? ORDER BY id DESC LIMIT 200"
                )
            else:
                q = "SELECT id, text, category, trust, status FROM summaries WHERE text LIKE ? ORDER BY id DESC LIMIT 200"
            for r in self.conn.execute(q, (like,)):
                rows.append(("summary", int(r["id"]), str(r["text"]), str(r["category"]), str(r["trust"]), str(r["status"])))
        table.clear()
        for kind, oid, text, category, trust, status in rows:
            short = text.replace("\n", " ")
            if len(short) > 90:
                short = short[:87] + "…"
            table.add_row(str(oid), kind, short, category, trust, status, key=f"{kind}:{oid}")
        if not rows:
            self.query_one("#mem_detail", Markdown).update("_Không có ký ức khớp._")
            self._set_detail_buttons(None)
        elif self.selected is None:
            self.query_one("#mem_detail", Markdown).update("_Chọn một dòng để xem chi tiết._")
            self._set_detail_buttons(None)

    def _refresh_audit(self) -> None:
        if self.conn is None:
            return
        table = self.query_one("#audit_table", DataTable)
        table.clear()
        for r in self.conn.execute(
            "SELECT ts, action, target_type, target_id, detail FROM audit_log ORDER BY id DESC LIMIT 100"
        ):
            detail = str(r["detail"] or "").replace("\n", " ")
            if len(detail) > 80:
                detail = detail[:77] + "…"
            target = f"{r['target_type'] or ''}:{r['target_id'] or ''}".strip(":")
            table.add_row(db.fmt_ts(r["ts"]), str(r["action"]), target, detail)

    def _set_detail_buttons(self, row: Any) -> None:
        pin = self.query_one("#mem_pin", Button)
        unpin = self.query_one("#mem_unpin", Button)
        approve = self.query_one("#mem_approve", Button)
        reject = self.query_one("#mem_reject", Button)
        forget_btn = self.query_one("#mem_forget", Button)
        if row is None:
            for b in (pin, unpin, approve, reject, forget_btn):
                b.disabled = True
            return
        kind = str(row["_kind"])
        status = str(row["status"])
        trust = str(row["trust"])
        pin.disabled = not (kind == "fact" and status == "active")
        unpin.disabled = not (kind == "fact" and bool(row["pinned"]))
        approve.disabled = not (status == "quarantined" or trust == "quarantined")
        reject.disabled = not (status == "quarantined" or trust == "quarantined")
        forget_btn.disabled = False

    def _load_settings(self) -> None:
        if self.conn is None:
            return
        cfg = config.resolve_llm_config(self.conn, offline=self.offline)
        self.query_one("#set_base_url", Input).value = str(cfg.get("base_url") or "")
        self.query_one("#set_model", Input).value = str(cfg.get("model") or "")
        self.query_one("#set_api_key", Input).value = ""
        self.query_one("#set_preflight", Switch).value = bool(config.get_setting(self.conn, "llm.preflight", True))
        self.query_one("#set_stream", Switch).value = bool(cfg.get("stream", True))
        self.query_one("#set_max_output_tokens", Input).value = str(cfg.get("max_output_tokens", 16384))
        emb = config.resolve_embedding_config(self.conn, offline=self.offline)
        self.query_one("#set_embedding_provider", Select).value = str(emb.get("provider") or "local")
        self.query_one("#set_embedding_api_key", Input).value = ""
        self.query_one("#set_embedding_info", Static).update(
            f"[#9aa7b4]Đang dùng:[/] [#e6edf3]{escape(str(emb.get('model') or ''))}[/]  "
            f"[#9aa7b4]· API key:[/] [#e6edf3]{'đã đặt' if emb.get('api_key') else 'chưa đặt'}[/]"
        )
        dec = _load_decision_config()
        dec_enabled = str(dec.get("enabled", "auto")).strip().lower() not in {"0", "false", "no", "off", "disabled"}
        self.query_one("#set_decision_enabled", Switch).value = dec_enabled
        self.query_one("#set_decision_api_key", Input).value = ""
        self.query_one("#set_decision_info", Static).update(
            f"[#9aa7b4]Model:[/] [#e6edf3]{escape(config.DECISION_MODEL)}[/]  "
            f"[#9aa7b4]· Base URL:[/] [#e6edf3]{escape(config.DECISION_BASE_URL)}[/]  "
            f"[#9aa7b4]· API key:[/] [#e6edf3]{'đã đặt' if _decision_key_set(dec) else 'chưa đặt'}[/]"
        )
        self.query_one("#set_db_info", Static).update(
            f"[#9aa7b4]Database:[/] [#e6edf3]{escape(str(self.db_path))}[/]  "
            f"[#9aa7b4]· LLM key:[/] [#e6edf3]{'đã đặt' if cfg.get('api_key') else 'chưa đặt'}[/]"
        )

    @on(Button.Pressed)
    async def _on_button(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "home_go_remember":
            self.query_one("#tabs", TabbedContent).active = "tab_remember"
            self.query_one("#retain_text", TextArea).focus()
        elif bid == "home_go_recall":
            self.query_one("#tabs", TabbedContent).active = "tab_recall"
            self.query_one("#recall_query", Input).focus()
        elif bid == "home_go_memories":
            self.query_one("#tabs", TabbedContent).active = "tab_memories"
            self.query_one("#mem_search", Input).focus()
        elif bid == "retain_btn":
            await self._do_retain()
        elif bid == "retain_file_btn":
            await self._do_ingest()
        elif bid == "retain_clear":
            self.query_one("#retain_text", TextArea).text = ""
            self.query_one("#retain_result", Markdown).update("")
            self.query_one("#retain_status", Static).update("")
        elif bid == "recall_btn":
            await self._do_recall()
        elif bid == "recall_clear":
            self.query_one("#recall_query", Input).value = ""
            self.query_one("#recall_result", Markdown).update("")
            self.query_one("#recall_status", Static).update("")
        elif bid == "mem_refresh":
            self._refresh_memories()
        elif bid == "mem_pin":
            self._pin_selected(True)
        elif bid == "mem_unpin":
            self._pin_selected(False)
        elif bid == "mem_approve":
            self._review_selected(True)
        elif bid == "mem_reject":
            self._review_selected(False)
        elif bid == "mem_forget":
            self._confirm_forget()
        elif bid == "mem_forget_query_btn":
            self._confirm_forget_query()
        elif bid == "set_save":
            await self._save_settings()
        elif bid == "set_test":
            await self._test_llm()
        elif bid == "set_test_embedding":
            await self._test_embedding()
        elif bid == "set_doctor":
            await self._run_doctor()
        elif bid == "set_reindex":
            await self._reindex()
        elif bid == "audit_undo":
            self._confirm_undo()
        elif bid == "audit_refresh":
            self._refresh_audit()

    @on(DataTable.RowSelected, "#mem_table")
    def _row_selected(self, event: DataTable.RowSelected) -> None:
        key = str(event.row_key.value)
        if ":" not in key:
            return
        kind, _, oid_s = key.partition(":")
        try:
            oid = int(oid_s)
        except ValueError:
            return
        self.selected = (kind, oid)
        self._show_detail(kind, oid)

    def _show_detail(self, kind: str, oid: int) -> None:
        if self.conn is None:
            return
        table = "facts" if kind == "fact" else "summaries"
        row = self.conn.execute(f"SELECT * FROM {table} WHERE id=?", (oid,)).fetchone()
        if row is None:
            self.query_one("#mem_detail", Markdown).update("_Không tìm thấy._")
            self._set_detail_buttons(None)
            return
        data = dict(row)
        data["_kind"] = kind
        lines = [f"### {kind}:{oid}", "", str(row["text"]), ""]
        lines.append(f"- **Category:** `{row['category']}`")
        lines.append(f"- **Trust:** `{row['trust']}` · **Status:** `{row['status']}`")
        if kind == "fact":
            lines.append(f"- **Network:** `{row['network']}` · **Pinned:** `{bool(row['pinned'])}`")
            if row["subject"] or row["predicate"] or row["object"]:
                lines.append(f"- **Slot:** `{row['subject']}` / `{row['predicate']}` / `{row['object']}`")
            lines.append(f"- **Sources:** `{row['source_ids']}`")
        else:
            lines.append(f"- **Sources:** `{row['source_ids']}`")
        pending = self.conn.execute(
            "SELECT reason, old_fact_id FROM pending_reviews WHERE (fact_id=? OR summary_id=?) AND status='pending' ORDER BY id DESC LIMIT 1",
            (oid, oid),
        ).fetchone()
        if pending is not None:
            lines.append(f"- **Pending review:** `{pending['reason']}` (old fact: `{pending['old_fact_id']}`)")
        self.query_one("#mem_detail", Markdown).update("\n".join(lines))
        self._set_detail_buttons(data)

    def _pin_selected(self, pinned: bool) -> None:
        if self.selected is None or self.selected[0] != "fact" or self.memory is None:
            return
        try:
            self.memory.pin(self.selected[1], pinned=pinned)
            self._refresh_all()
            self._show_detail("fact", self.selected[1])
        except Exception as exc:
            self._set_detail(f"### Lỗi pin\n\n{exc}")

    def _review_selected(self, approve: bool) -> None:
        if self.selected is None or self.memory is None:
            return
        kind, oid = self.selected
        try:
            if approve:
                self.memory.review_approve(kind, oid)
            else:
                self.memory.review_reject(kind, oid)
            self._refresh_all()
            self._show_detail(kind, oid)
        except Exception as exc:
            self._set_detail(f"### Lỗi review\n\n{exc}")

    def _confirm_forget(self) -> None:
        if self.selected is None:
            return
        kind, oid = self.selected

        def callback(ok: bool | None) -> None:
            if ok:
                self.run_worker(self._do_forget(kind, oid), exclusive=True)

        self.app.push_screen(
            ConfirmScreen(f"Xoá thật {kind}:{oid}? Hành động này không thể hoàn tác."),
            callback,
        )

    async def _do_forget(self, kind: str, oid: int) -> None:
        if self._busy:
            return
        self._busy = True
        self._set_detail("### Đang xoá thật và kiểm chứng từng byte…")
        try:
            res = await asyncio.to_thread(_worker_forget, self.db_path, kind, oid)
            self.selected = None
            self._refresh_all()
            self.query_one("#mem_detail", Markdown).update(
                f"### Đã xoá\n\n`{kind}:{oid}` — clean: `{res.get('clean')}`"
            )
            self._set_detail_buttons(None)
        except Exception as exc:
            self._set_detail(f"### Lỗi forget\n\n{exc}")
        finally:
            self._busy = False

    def _confirm_forget_query(self) -> None:
        query = self.query_one("#mem_forget_query", Input).value.strip()
        if not query:
            self._set_detail("### Forget theo query\n\nNhập query cần xoá trước.")
            return

        def callback(ok: bool | None) -> None:
            if ok:
                self.run_worker(self._do_forget_query(query), exclusive=True)

        self.app.push_screen(
            ConfirmScreen(f"Xoá thật mọi ký ức khớp query “{query}”? Hành động này không thể hoàn tác."),
            callback,
        )

    async def _do_forget_query(self, query: str) -> None:
        if self._busy:
            return
        self._busy = True
        self._set_detail("### Đang xoá theo query và kiểm chứng từng byte…")
        try:
            res = await asyncio.to_thread(_worker_forget_query, self.db_path, query)
            self.selected = None
            self._refresh_all()
            self.query_one("#mem_detail", Markdown).update(
                "### Đã xoá theo query\n\n"
                f"- Facts: `{res.get('deleted_facts', 0)}`\n"
                f"- Summaries: `{res.get('deleted_summaries', 0)}`\n"
                f"- Clean: `{res.get('clean')}`"
            )
            self._set_detail_buttons(None)
        except Exception as exc:
            self._set_detail(f"### Lỗi forget query\n\n{exc}")
        finally:
            self._busy = False

    async def _do_retain(self) -> None:
        if self._busy:
            return
        text = self.query_one("#retain_text", TextArea).text.strip()
        if not text:
            self._set_status("#retain_status", "Nhập nội dung cần ghi nhớ.", "#f0c674")
            return
        session = self.query_one("#retain_session", Input).value.strip() or None
        actor = self.query_one("#retain_actor", Input).value.strip() or "user"
        trust = str(self.query_one("#retain_trust", Select).value or "trusted")
        defaults: dict[str, Any] = {"actor": actor, "trust": trust}
        if session:
            defaults["session_id"] = session
        self._busy = True
        button = self.query_one("#retain_btn", Button)
        button.disabled = True
        self._set_status("#retain_status", "Đang gọi LLM, nén trích xuất và kiểm chứng quote…", "#58a6ff")
        self.query_one("#retain_result", Markdown).update("")
        try:
            res = await asyncio.to_thread(_worker_retain, self.db_path, text, defaults, self.offline)
            self._refresh_all()
            self.query_one("#retain_result", Markdown).update(self._render_retain(res))
            self._set_status("#retain_status", "Đã ghi nhớ.", "#3fb950")
        except Exception as exc:
            self._set_status("#retain_status", f"Lỗi: {exc}", "#f85149")
        finally:
            self._busy = False
            button.disabled = False

    async def _do_ingest(self) -> None:
        if self._busy:
            return
        path = self.query_one("#retain_file", Input).value.strip()
        if not path:
            self._set_status("#retain_status", "Nhập đường dẫn file JSONL cần ingest.", "#f0c674")
            return
        self._busy = True
        button = self.query_one("#retain_file_btn", Button)
        button.disabled = True
        self._set_status("#retain_status", "Đang ingest file JSONL…", "#58a6ff")
        self.query_one("#retain_result", Markdown).update("")
        try:
            res = await asyncio.to_thread(_worker_ingest, self.db_path, path, self.offline)
            self._refresh_all()
            lines = [
                "### Kết quả ingest",
                f"- Sessions: `{res.get('sessions', 0)}`",
                f"- Summaries: `{res.get('summaries', 0)}`",
                f"- Facts: `{res.get('facts', 0)}`",
            ]
            errors = res.get("errors") or []
            if errors:
                lines.append(f"- Lỗi: `{len(errors)}`")
                for err in errors[:5]:
                    lines.append(f"  - `{err.get('session_id')}`: {err.get('error')}")
            self.query_one("#retain_result", Markdown).update("\n".join(lines))
            self._set_status("#retain_status", "Đã ingest file.", "#3fb950")
        except Exception as exc:
            self._set_status("#retain_status", f"Lỗi ingest: {exc}", "#f85149")
        finally:
            self._busy = False
            button.disabled = False

    def _render_retain(self, res: dict[str, Any]) -> str:
        lines = ["### Kết quả"]
        if res.get("skipped"):
            lines.append("Tất cả tin nhắn đã có trong memory — bỏ qua, không gọi LLM lại.")
            return "\n".join(lines)
        sid = res.get("summary_id")
        if sid and self.conn is not None:
            row = self.conn.execute("SELECT text, category FROM summaries WHERE id=?", (sid,)).fetchone()
            if row is not None:
                lines.append(f"**Tóm tắt `summary:{sid}`** · `{row['category']}`")
                lines.append("")
                lines.append(f"> {row['text']}")
                lines.append("")
        if res.get("fact_ids"):
            lines.append("**Facts mới:**")
            for fid in res["fact_ids"]:
                row = self.conn.execute("SELECT text, category, trust FROM facts WHERE id=?", (fid,)).fetchone()
                if row is not None:
                    lines.append(f"- `fact:{fid}` · `{row['category']}` · {row['trust']} — {row['text']}")
            lines.append("")
        if res.get("merged_fact_ids"):
            lines.append("**Đã gộp:** " + ", ".join(f"`fact:{i}`" for i in res["merged_fact_ids"]))
        if res.get("superseded_fact_ids"):
            lines.append("**Đã thay thế (superseded):** " + ", ".join(f"`fact:{i}`" for i in res["superseded_fact_ids"]))
        if res.get("skipped_fact_ids"):
            lines.append("**Đã bỏ qua (đã có):** " + ", ".join(f"`fact:{i}`" for i in res["skipped_fact_ids"]))
        return "\n".join(lines)

    async def _do_recall(self) -> None:
        if self._busy:
            return
        query = self.query_one("#recall_query", Input).value.strip()
        if not query:
            self._set_status("#recall_status", "Nhập câu hỏi.", "#f0c674")
            return
        cat = str(self.query_one("#recall_category", Select).value or "all")
        category = None if cat == "all" else cat
        self._busy = True
        button = self.query_one("#recall_btn", Button)
        button.disabled = True
        self._set_status("#recall_status", "Đang tìm trong ký ức…", "#58a6ff")
        self.query_one("#recall_result", Markdown).update("")
        try:
            res = await asyncio.to_thread(_worker_recall, self.db_path, query, category, self.offline)
            self.query_one("#recall_result", Markdown).update(self._render_recall(res))
            if res.get("abstain"):
                self._set_status("#recall_status", f"Không đủ chắc — {res.get('reason') or 'abstain'}", "#f0c674")
            else:
                self._set_status("#recall_status", f"Tìm thấy {len(res.get('items', []))} bằng chứng.", "#3fb950")
        except Exception as exc:
            self._set_status("#recall_status", f"Lỗi: {exc}", "#f85149")
        finally:
            self._busy = False
            button.disabled = False

    def _render_recall(self, res: dict[str, Any]) -> str:
        if res.get("abstain"):
            return f"### Tôi không nhớ\n\n_{res.get('reason') or 'không đủ bằng chứng'}_"
        lines = ["### Bằng chứng", ""]
        for it in res.get("items", []):
            lines.append(f"- `{it.get('citation', '')}` {it.get('text', '')}")
        decision = res.get("decision") or {}
        if decision.get("used"):
            lines.append("")
            lines.append(
                f"_Decision model: `{decision.get('model')}` · giữ {len(decision.get('kept_ids', []))} candidate._"
            )
        lines.append("")
        lines.append("```text")
        lines.append(str(res.get("text") or ""))
        lines.append("```")
        return "\n".join(lines)

    async def _save_settings(self) -> None:
        if self.conn is None:
            return
        base = self.query_one("#set_base_url", Input).value.strip()
        model = self.query_one("#set_model", Input).value.strip()
        key = self.query_one("#set_api_key", Input).value.strip()
        decision_enabled = bool(self.query_one("#set_decision_enabled", Switch).value)
        decision_key = self.query_one("#set_decision_api_key", Input).value.strip()
        embedding_provider = str(self.query_one("#set_embedding_provider", Select).value or "local")
        embedding_key = self.query_one("#set_embedding_api_key", Input).value.strip()
        if not base or not model:
            self._set_status("#set_status", "Cần nhập Base URL và Model.", "#f0c674")
            return
        old_emb = config.resolve_embedding_config(self.conn, offline=self.offline)
        old_provider = str(old_emb.get("provider") or "local")
        if embedding_provider == "remote" and not embedding_key and not old_emb.get("api_key"):
            self._set_status("#set_status", "Cần nhập API key cho embedding API.", "#f0c674")
            return
        try:
            max_output_tokens = int(self.query_one("#set_max_output_tokens", Input).value.strip())
        except ValueError:
            self._set_status("#set_status", "Max output tokens phải là số nguyên dương.", "#f0c674")
            return
        if max_output_tokens <= 0:
            self._set_status("#set_status", "Max output tokens phải là số nguyên dương.", "#f0c674")
            return
        try:
            _save_llm_config(base, model, key)
            _save_decision_config(decision_enabled, decision_key)
            _save_embedding_config(embedding_provider, embedding_key)
            with self.conn:
                config.set_setting(self.conn, "llm.preflight", bool(self.query_one("#set_preflight", Switch).value))
                config.set_setting(self.conn, "llm.stream", bool(self.query_one("#set_stream", Switch).value))
                config.set_setting(self.conn, "llm.max_output_tokens", max_output_tokens)
                config.set_setting(self.conn, "embedding.provider", embedding_provider)
            self._load_settings()
            self._refresh_all()
            if embedding_provider != old_provider:
                self._busy = True
                try:
                    res = await asyncio.to_thread(_worker_reembed, self.db_path)
                    self._set_status(
                        "#set_status",
                        f"Đã lưu và tạo embedding ({res.get('model')}): "
                        f"{res.get('facts', 0)} facts, {res.get('summaries', 0)} summaries.",
                        "#3fb950",
                    )
                except Exception as exc:
                    self._set_status(
                        "#set_status",
                        f"Đã lưu nhưng lỗi tạo embedding: {exc}. Bấm Rebuild index để thử lại.",
                        "#f85149",
                    )
                finally:
                    self._busy = False
            else:
                self._set_status("#set_status", "Đã lưu cài đặt.", "#3fb950")
        except Exception as exc:
            self._set_status("#set_status", f"Lỗi lưu: {exc}", "#f85149")

    async def _test_embedding(self) -> None:
        if self._busy:
            return
        provider = str(self.query_one("#set_embedding_provider", Select).value or "local")
        key = self.query_one("#set_embedding_api_key", Input).value.strip()
        if provider == "remote" and not key:
            resolved = config.resolve_embedding_config(self.conn, offline=self.offline)
            key = str(resolved.get("api_key") or "")
            if not key:
                self._set_status("#set_status", "Cần nhập API key cho embedding API.", "#f0c674")
                return
        self._busy = True
        button = self.query_one("#set_test_embedding", Button)
        button.disabled = True
        self._set_status("#set_status", "Đang kiểm tra embedding…", "#58a6ff")
        try:
            res = await asyncio.to_thread(_worker_ping_embedding, provider, key)
            self._set_status(
                "#set_status",
                f"Embedding OK — {res.get('model')} ({res.get('dim')} chiều).",
                "#3fb950",
            )
        except Exception as exc:
            self._set_status("#set_status", f"Lỗi embedding: {exc}", "#f85149")
        finally:
            self._busy = False
            button.disabled = False

    async def _test_llm(self) -> None:
        if self._busy:
            return
        base = self.query_one("#set_base_url", Input).value.strip()
        model = self.query_one("#set_model", Input).value.strip()
        key = self.query_one("#set_api_key", Input).value.strip()
        if not base or not model:
            self._set_status("#set_status", "Cần nhập Base URL và Model.", "#f0c674")
            return
        self._busy = True
        button = self.query_one("#set_test", Button)
        button.disabled = True
        self._set_status("#set_status", "Đang kiểm tra kết nối LLM…", "#58a6ff")
        try:
            try:
                max_output_tokens = int(self.query_one("#set_max_output_tokens", Input).value.strip())
            except ValueError:
                max_output_tokens = 16384
            if max_output_tokens <= 0:
                max_output_tokens = 16384
            cfg = _llm_cfg(
                base,
                model,
                _resolve_key(key),
                stream=bool(self.query_one("#set_stream", Switch).value),
                max_output_tokens=max_output_tokens,
            )
            res = await asyncio.to_thread(_worker_ping, cfg)
            self._set_status("#set_status", f"Kết nối OK — model trả lời: {str(res)[:120]}", "#3fb950")
        except Exception as exc:
            self._set_status("#set_status", f"Lỗi kết nối: {exc}", "#f85149")
        finally:
            self._busy = False
            button.disabled = False

    async def _run_doctor(self) -> None:
        if self._busy:
            return
        self._busy = True
        button = self.query_one("#set_doctor", Button)
        button.disabled = True
        self._set_status("#set_status", "Đang chạy doctor…", "#58a6ff")
        try:
            res = await asyncio.to_thread(doctor.run_doctor, self.db_path, True, self.offline)
            self.query_one("#set_doctor_out", Markdown).update(
                "### Doctor\n\n```json\n" + json.dumps(res, ensure_ascii=False, indent=2) + "\n```"
            )
            self._set_status("#set_status", "Doctor xong." if res.get("ok") else "Doctor có lỗi.", "#3fb950" if res.get("ok") else "#f85149")
        except Exception as exc:
            self._set_status("#set_status", f"Lỗi doctor: {exc}", "#f85149")
        finally:
            self._busy = False
            button.disabled = False

    def _confirm_undo(self) -> None:
        def callback(ok: bool | None) -> None:
            if ok:
                self.run_worker(self._do_undo(), exclusive=True)

        self.app.push_screen(
            ConfirmScreen(
                "Hoàn tác lần ghi nhớ gần nhất? Fact/summary tạo mới sẽ bị xoá và fact bị supersede sẽ được khôi phục.",
                confirm_label="Hoàn tác",
                confirm_variant="warning",
            ),
            callback,
        )

    async def _do_undo(self) -> None:
        if self._busy:
            return
        self._busy = True
        self._set_status("#audit_status", "Đang hoàn tác lần ghi gần nhất…", "#58a6ff")
        try:
            res = await asyncio.to_thread(_worker_undo, self.db_path)
            self._refresh_all()
            self._set_status(
                "#audit_status",
                f"Đã hoàn tác op #{res.get('op_id')}: xoá {res.get('deleted_facts', 0)} facts, "
                f"{res.get('deleted_summaries', 0)} summaries; khôi phục {res.get('restored_facts', 0)} facts.",
                "#3fb950",
            )
        except Exception as exc:
            self._set_status("#audit_status", f"Lỗi hoàn tác: {exc}", "#f85149")
        finally:
            self._busy = False

    async def _reindex(self) -> None:
        if self._busy:
            return
        self._busy = True
        button = self.query_one("#set_reindex", Button)
        button.disabled = True
        self._set_status("#set_status", "Đang rebuild vector index…", "#58a6ff")
        try:
            res = await asyncio.to_thread(_worker_reindex, self.db_path)
            self._set_status(
                "#set_status",
                f"Đã rebuild index: {res.get('facts', 0)} facts, {res.get('summaries', 0)} summaries.",
                "#3fb950",
            )
        except Exception as exc:
            self._set_status("#set_status", f"Lỗi rebuild index: {exc}", "#f85149")
        finally:
            self._busy = False
            button.disabled = False

    @on(Input.Changed, "#mem_search")
    def _search_changed(self) -> None:
        self._refresh_memories()

    @on(Select.Changed, "#mem_filter")
    def _filter_changed(self) -> None:
        self._refresh_memories()

    def action_refresh(self) -> None:
        self._refresh_all()

    def action_quit(self) -> None:
        self.app.exit()


class AesthezyApp(App):
    TITLE = "Aesthezy"
    SUB_TITLE = "local-first memory"
    CSS = """
    Screen { background: #0b0f14; color: #e6edf3; }
    #setup_scroll { align: center top; padding: 2 4; }
    #setup_brand { color: #58a6ff; text-style: bold; text-align: center; margin-top: 1; }
    #setup_tagline { color: #9aa7b4; text-align: center; margin-bottom: 1; }
    #setup_card { width: 78; height: auto; border: round #2a3644; background: #111820; padding: 1 2; margin: 1 0; }
    .card_title { text-style: bold; color: #e6edf3; margin-bottom: 1; }
    .step_label { color: #58a6ff; text-style: bold; margin-top: 1; }
    .field_label { color: #9aa7b4; margin-top: 0; }
    .hint { color: #9aa7b4; }
    .button_row { height: auto; margin-top: 1; }
    Button { margin-right: 1; background: #111820; color: #e6edf3; border: round #2a3644; }
    Button:hover { background: #1a2330; border: round #58a6ff; }
    Button.-primary { background: #1f4d7a; color: #e6edf3; border: round #58a6ff; }
    Button.-success { background: #1f5a32; color: #e6edf3; border: round #3fb950; }
    Button.-warning { background: #5a4318; color: #e6edf3; border: round #d29922; }
    Button.-error { background: #5a2a2a; color: #e6edf3; border: round #f85149; }
    Button:disabled { background: #0f151c; color: #6e7b8a; border: round #1a2330; }
    Input { background: #0f151c; color: #e6edf3; border: round #2a3644; }
    Input:focus { border: round #58a6ff; }
    Tabs { background: #0f151c; }
    Tab { color: #9aa7b4; }
    Tab.-active { color: #58a6ff; text-style: bold; }
    DataTable { background: #0f151c; border: round #2a3644; }
    #setup_status { margin-top: 1; min-height: 1; }
    .footer_hint { color: #6e7b8a; text-align: center; margin-top: 1; }
    #main_root { height: 1fr; }
    #topbar { height: 3; background: #111820; border-bottom: solid #2a3644; padding: 0 2; align: center middle; }
    #brand { color: #58a6ff; text-style: bold; width: auto; margin-right: 2; }
    #top_status { color: #9aa7b4; width: 1fr; text-align: right; }
    TabbedContent { height: 1fr; }
    TabPane { padding: 1 2; }
    .page_title { text-style: bold; color: #e6edf3; margin-bottom: 1; }
    #stat_row { height: auto; margin-bottom: 1; }
    .stat_card { width: 1fr; height: 5; border: round #2a3644; background: #111820; padding: 0 1; margin-right: 1; content-align: center middle; }
    .section_heading { text-style: bold; color: #58a6ff; margin-top: 1; }
    #home_recent { height: auto; }
    #retain_text { height: 8; border: round #2a3644; background: #0f151c; }
    .form_row { height: auto; margin-top: 1; }
    .form_row Input { width: 1fr; margin-right: 1; }
    .form_row Select { width: 24; }
    #retain_status, #recall_status, #set_status { min-height: 1; margin-top: 1; }
    #retain_result, #recall_result { height: auto; }
    #memories_root { height: 1fr; }
    #audit_root { height: 1fr; }
    #audit_table { height: 1fr; }
    #mem_split { height: 1fr; }
    #mem_table_wrap { width: 3fr; height: 1fr; }
    #mem_table { height: 1fr; }
    #mem_detail_wrap { width: 2fr; height: 1fr; border: round #2a3644; background: #0f151c; padding: 1; margin-left: 1; }
    #mem_detail { height: auto; }
    .detail_actions { grid-size: 2 3; grid-gutter: 0 1; height: auto; margin-top: 1; }
    .detail_actions Button { width: 1fr; margin-right: 0; }
    #settings_scroll { height: 1fr; }
    #set_doctor_out { height: auto; }
    #confirm_card { width: 60; height: auto; border: round #f85149; background: #111820; padding: 1 2; }
    #confirm_msg { margin-bottom: 1; }
    """

    def __init__(self, db_path: Path, force_setup: bool = False, offline: bool = False) -> None:
        super().__init__()
        self.db_path = Path(db_path)
        self.force_setup = force_setup
        self.offline = offline

    def on_mount(self) -> None:
        if self.force_setup or not self.db_path.exists() or not _llm_configured_for(self.db_path):
            self.push_screen(SetupScreen(self.db_path, self.offline))
        else:
            self.open_main(self.db_path)

    def open_main(self, path: Path) -> None:
        self.db_path = Path(path)
        if len(self.screen_stack) > 1:
            self.pop_screen()
        self.push_screen(MainScreen(self.db_path, self.offline))


def run_tui(db_path: str | Path, force_setup: bool = False, offline: bool = False) -> int:
    app = AesthezyApp(Path(db_path), force_setup=force_setup, offline=offline)
    app.run()
    return 0
