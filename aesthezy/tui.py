"""Aesthezy TUI — guided, no-command memory workspace (Textual)."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from rich.markup import escape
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

from . import Memory, config, db, doctor
from .forget import forget as forget_memory
from .llm import LLMClient
from .recall import recall
from .retain import retain


def _file_llm() -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = config.load_file_config()
    llm = cfg.get("llm") if isinstance(cfg.get("llm"), dict) else {}
    return cfg, dict(llm)


def _detect_provider(base_url: str) -> str:
    return "capy" if "api.capy.ai" in base_url.lower() else "openai"


def _prefill_llm() -> tuple[str, str, bool, str]:
    _, llm = _file_llm()
    base = os.environ.get("AESTHEZY_LLM_BASE_URL") or str(llm.get("base_url") or "")
    model = os.environ.get("AESTHEZY_LLM_MODEL") or str(llm.get("model") or "")
    has_key = bool(
        os.environ.get("AESTHEZY_LLM_API_KEY")
        or str(llm.get("api_key") or "").strip()
    )
    project_id = (
        os.environ.get("AESTHEZY_CAPY_PROJECT_ID")
        or os.environ.get("CAPY_PROJECT_ID")
        or str(llm.get("capy_project_id") or "")
    )
    return base, model, has_key, project_id


def _resolve_key(input_key: str) -> str:
    if input_key.strip():
        return input_key.strip()
    env = os.environ.get("AESTHEZY_LLM_API_KEY", "").strip()
    if env:
        return env
    _, llm = _file_llm()
    return str(llm.get("api_key") or "").strip()


def _llm_cfg(base_url: str, model: str, api_key: str, project_id: str = "") -> dict[str, Any]:
    base = base_url.strip().rstrip("/")
    model = model.strip()
    provider = _detect_provider(base)
    return {
        "provider": provider,
        "base_url": base,
        "model": model,
        "api_key": api_key,
        "configured": bool(base and model),
        "enabled": bool(base and model),
        "offline": False,
        "temperature": 0.0,
        "max_output_tokens": 4096,
        "max_input_tokens": 6000,
        "timeout_s": 90,
        "max_calls_per_day": 500,
        "batch_messages": 20,
        "capy_project_id": project_id.strip(),
        "capy_reasoning_mode": "none",
        "capy_timeout_s": 180,
        "capy_poll_initial_s": 1.0,
        "capy_poll_max_s": 10.0,
        "capy_ping_thread": False,
    }


def _save_llm_config(base_url: str, model: str, api_key: str, project_id: str = "") -> None:
    cfg, llm = _file_llm()
    base = base_url.strip().rstrip("/")
    provider = _detect_provider(base)
    llm["provider"] = provider
    llm["base_url"] = base
    llm["model"] = model.strip()
    llm["capy_project_id"] = project_id.strip()
    if provider == "capy":
        llm.setdefault("capy_reasoning_mode", "none")
        llm.setdefault("capy_timeout_s", 180)
        llm.setdefault("capy_ping_thread", False)
    if api_key.strip():
        llm["api_key"] = api_key.strip()
    cfg["llm"] = llm
    config.save_file_config(cfg)


def _llm_configured_for(path: Path) -> bool:
    try:
        conn = db.connect(path)
        try:
            cfg = config.resolve_llm_config(conn, offline=False)
            if not cfg.get("configured"):
                return False
            if cfg.get("provider") == "capy" and not cfg.get("capy_project_id"):
                return False
            return True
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


def _worker_ping(cfg: dict[str, Any]) -> dict[str, Any]:
    conn = db.init_db(":memory:")
    try:
        return LLMClient(conn, cfg=cfg).ping()
    finally:
        conn.close()


class ConfirmScreen(ModalScreen[bool]):
    BINDINGS = [Binding("escape", "cancel", "Huỷ")]

    def __init__(self, message: str) -> None:
        super().__init__()
        self.message = message

    def compose(self) -> ComposeResult:
        with Container(id="confirm_card"):
            yield Static(self.message, id="confirm_msg")
            with Horizontal(classes="button_row"):
                yield Button("Huỷ", id="confirm_no", variant="default")
                yield Button("Xoá thật", id="confirm_yes", variant="error")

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
        base, model, has_key, project_id = _prefill_llm()
        key_placeholder = "đã lưu — để trống để giữ" if has_key else "sk-... / capy_... (có thể để trống nếu local)"
        with VerticalScroll(id="setup_scroll"):
            yield Static("AESTHEZY", id="setup_brand")
            yield Static("Trí nhớ local-first trong một tệp SQLite", id="setup_tagline")
            with Container(id="setup_card"):
                yield Static("Bắt đầu", classes="card_title")
                yield Static("1 · Nơi lưu memory", classes="step_label")
                yield Label("Đường dẫn database", classes="field_label")
                yield Input(value=str(self.db_path), id="setup_db_path", placeholder="aesthezy.db")
                yield Static("2 · Kết nối LLM (bắt buộc để ghi nhớ)", classes="step_label")
                yield Label("Base URL (OpenAI-compatible hoặc Capy API)", classes="field_label")
                yield Input(value=base, id="setup_base_url", placeholder="https://.../v1 hoặc https://api.capy.ai/api/v1")
                yield Label("Model", classes="field_label")
                yield Input(value=model, id="setup_model", placeholder="kilo-auto/free hoặc particle/particle-1")
                yield Label("API key", classes="field_label")
                yield Input(password=True, id="setup_api_key", placeholder=key_placeholder)
                yield Label("Project ID (Capy — bắt buộc nếu dùng Capy API)", classes="field_label")
                yield Input(value=project_id, id="setup_project_id", placeholder="project id trên capy.ai")
                yield Static(
                    "Capy: base URL chứa api.capy.ai sẽ tự dùng Capy mode; cần Project ID. Model free: particle/particle-1.",
                    classes="hint",
                )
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

    def _values(self) -> tuple[str, str, str, str, str]:
        return (
            self.query_one("#setup_db_path", Input).value.strip(),
            self.query_one("#setup_base_url", Input).value.strip(),
            self.query_one("#setup_model", Input).value.strip(),
            self.query_one("#setup_api_key", Input).value.strip(),
            self.query_one("#setup_project_id", Input).value.strip(),
        )

    def _status(self, text: str, color: str = "#9aa7b4") -> None:
        self.query_one("#setup_status", Static).update(f"[{color}]{escape(text)}[/]")

    @on(Button.Pressed, "#setup_test")
    async def _test(self) -> None:
        if self._busy:
            return
        db_path, base, model, key, project_id = self._values()
        if not base or not model:
            self._status("Cần nhập Base URL và Model.", "#f0c674")
            return
        if _detect_provider(base) == "capy" and not project_id:
            self._status("Cần nhập Project ID cho Capy API.", "#f0c674")
            return
        self._busy = True
        button = self.query_one("#setup_test", Button)
        button.disabled = True
        self._status("Đang kiểm tra kết nối LLM…", "#58a6ff")
        try:
            cfg = _llm_cfg(base, model, _resolve_key(key), project_id)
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
        db_path, base, model, key, project_id = self._values()
        if not db_path:
            self._status("Cần nhập đường dẫn database.", "#f0c674")
            return
        if not base or not model:
            self._status("Cần nhập Base URL và Model để ghi nhớ.", "#f0c674")
            return
        if _detect_provider(base) == "capy" and not project_id:
            self._status("Cần nhập Project ID cho Capy API.", "#f0c674")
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
                _save_llm_config(base, model, key, project_id)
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
                                ],
                                value="all",
                                id="mem_filter",
                                allow_blank=False,
                            )
                            yield Button("Làm mới", id="mem_refresh", variant="default")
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
                with TabPane("Cài đặt", id="tab_settings"):
                    with VerticalScroll(id="settings_scroll"):
                        yield Static("Cài đặt", classes="page_title")
                        yield Static("", id="set_db_info", classes="hint")
                        yield Static(
                            "Cấu hình LLM lưu vào ~/.aesthezy/config.json; biến môi trường AESTHEZY_LLM_* sẽ ưu tiên hơn.",
                            classes="hint",
                        )
                        yield Label("Base URL", classes="field_label")
                        yield Input(id="set_base_url")
                        yield Label("Model", classes="field_label")
                        yield Input(id="set_model")
                        yield Label("API key", classes="field_label")
                        yield Input(password=True, id="set_api_key", placeholder="để trống để giữ key hiện tại")
                        yield Label("Project ID (Capy — bắt buộc nếu dùng Capy API)", classes="field_label")
                        yield Input(id="set_project_id", placeholder="project id trên capy.ai")
                        with Horizontal(classes="form_row"):
                            yield Switch(value=True, id="set_preflight")
                            yield Label("Preflight ping trước khi retain", classes="switch_label")
                        with Horizontal(classes="button_row"):
                            yield Button("Lưu cài đặt", id="set_save", variant="primary")
                            yield Button("Kiểm tra LLM", id="set_test", variant="default")
                            yield Button("Chạy doctor", id="set_doctor", variant="default")
                        yield Static("", id="set_status")
                        yield Markdown("", id="set_doctor_out")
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
        self._load_settings()
        self._refresh_all()

    def on_unmount(self) -> None:
        if self.memory is not None:
            try:
                self.memory.close()
            except Exception:
                pass

    def _set_status(self, widget_id: str, text: str, color: str = "#9aa7b4") -> None:
        self.query_one(widget_id, Static).update(f"[{color}]{escape(text)}[/]")

    def _set_detail(self, text: str) -> None:
        self.query_one("#mem_detail", Markdown).update(text)

    def _refresh_all(self) -> None:
        if self.conn is None:
            return
        self._refresh_top()
        self._refresh_home()
        self._refresh_memories()

    def _refresh_top(self) -> None:
        conn = self.conn
        facts = conn.execute("SELECT count(*) FROM facts WHERE status='active'").fetchone()[0]
        summaries = conn.execute("SELECT count(*) FROM summaries WHERE status='active'").fetchone()[0]
        cfg = config.resolve_llm_config(conn, offline=self.offline)
        model = cfg.get("model") or "chưa cấu hình"
        self.query_one("#top_status", Static).update(
            f"[#9aa7b4]DB:[/] [#e6edf3]{escape(self.db_path.name)}[/]  "
            f"[#9aa7b4]·[/] [#e6edf3]{facts}[/] facts  "
            f"[#9aa7b4]·[/] [#e6edf3]{summaries}[/] summaries  "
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
        self.query_one("#set_project_id", Input).value = str(cfg.get("capy_project_id") or "")
        self.query_one("#set_preflight", Switch).value = bool(config.get_setting(self.conn, "llm.preflight", True))
        provider = str(cfg.get("provider") or "openai")
        self.query_one("#set_db_info", Static).update(
            f"[#9aa7b4]Database:[/] [#e6edf3]{escape(str(self.db_path))}[/]  "
            f"[#9aa7b4]· Provider:[/] [#e6edf3]{escape(provider)}[/]  "
            f"[#9aa7b4]· LLM key:[/] [#e6edf3]{'đã đặt' if cfg.get('api_key') else 'chưa đặt'}[/]  "
            f"[#9aa7b4]· Project ID:[/] [#e6edf3]{'đã đặt' if cfg.get('capy_project_id') else 'chưa đặt'}[/]"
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
        elif bid == "set_save":
            self._save_settings()
        elif bid == "set_test":
            await self._test_llm()
        elif bid == "set_doctor":
            await self._run_doctor()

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
        lines.append("")
        lines.append("```text")
        lines.append(str(res.get("text") or ""))
        lines.append("```")
        return "\n".join(lines)

    def _save_settings(self) -> None:
        if self.conn is None:
            return
        base = self.query_one("#set_base_url", Input).value.strip()
        model = self.query_one("#set_model", Input).value.strip()
        key = self.query_one("#set_api_key", Input).value.strip()
        project_id = self.query_one("#set_project_id", Input).value.strip()
        if not base or not model:
            self._set_status("#set_status", "Cần nhập Base URL và Model.", "#f0c674")
            return
        if _detect_provider(base) == "capy" and not project_id:
            self._set_status("#set_status", "Cần nhập Project ID cho Capy API.", "#f0c674")
            return
        try:
            _save_llm_config(base, model, key, project_id)
            with self.conn:
                config.set_setting(self.conn, "llm.preflight", bool(self.query_one("#set_preflight", Switch).value))
            self._load_settings()
            self._refresh_all()
            self._set_status("#set_status", "Đã lưu cài đặt.", "#3fb950")
        except Exception as exc:
            self._set_status("#set_status", f"Lỗi lưu: {exc}", "#f85149")

    async def _test_llm(self) -> None:
        if self._busy:
            return
        base = self.query_one("#set_base_url", Input).value.strip()
        model = self.query_one("#set_model", Input).value.strip()
        key = self.query_one("#set_api_key", Input).value.strip()
        project_id = self.query_one("#set_project_id", Input).value.strip()
        if not base or not model:
            self._set_status("#set_status", "Cần nhập Base URL và Model.", "#f0c674")
            return
        if _detect_provider(base) == "capy" and not project_id:
            self._set_status("#set_status", "Cần nhập Project ID cho Capy API.", "#f0c674")
            return
        self._busy = True
        button = self.query_one("#set_test", Button)
        button.disabled = True
        self._set_status("#set_status", "Đang kiểm tra kết nối LLM…", "#58a6ff")
        try:
            cfg = _llm_cfg(base, model, _resolve_key(key), project_id)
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
