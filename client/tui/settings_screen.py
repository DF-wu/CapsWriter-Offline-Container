"""Keyboard-first editor for the server's revisioned settings contract."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Select, Static

from .api import ApiError, EndpointResult, normalize_base_url, redact_secret
from .i18n import Translator


class SettingsApi(Protocol):
    async def settings(self) -> EndpointResult: ...

    async def save_settings(self, values: dict[str, object], revision: str) -> EndpointResult: ...


@dataclass(frozen=True)
class SettingsField:
    key: str
    label: str
    kind: str
    description: str
    saved: object
    effective: object
    next_value: object
    source: str
    environment: str
    locked: bool
    choices: tuple[str, ...]
    minimum: int | float | None
    maximum: int | float | None

    @classmethod
    def from_payload(cls, item: object) -> SettingsField:
        if not isinstance(item, dict):
            raise ValueError("invalid field")
        key, kind = item.get("key"), item.get("type")
        if not isinstance(key, str) or not key or kind not in ("boolean", "integer", "number", "string"):
            raise ValueError("invalid field")
        choices = item.get("choices", [])
        if not isinstance(choices, list) or any(not isinstance(choice, str) for choice in choices):
            raise ValueError("invalid choices")
        if kind == "string" and not choices:
            raise ValueError("missing choices")

        def bound(name):
            value = item.get(name)
            if value is None or type(value) in (int, float):
                return value
            raise ValueError("invalid field limit")

        return cls(
            key=key,
            label=str(item.get("label") or key),
            kind=kind,
            description=str(item.get("description") or ""),
            saved=item.get("saved_value"),
            effective=item.get("value"),
            next_value=item.get("next_value"),
            source=str(item.get("source") or "default"),
            environment=str(item.get("environment_variable") or ""),
            locked=item.get("overridden_by_environment") is True,
            choices=tuple(choices),
            minimum=bound("minimum"),
            maximum=bound("maximum"),
        )

    def parse_number(self, value: str) -> int | float | None:
        raw = value.strip()
        if not raw:
            return None
        try:
            parsed = int(raw) if self.kind == "integer" else float(raw)
        except ValueError as exc:
            raise ValueError("number") from exc
        if isinstance(parsed, float) and not math.isfinite(parsed):
            raise ValueError("number")
        if self.minimum is not None and parsed < self.minimum:
            raise ValueError("range")
        if self.maximum is not None and parsed > self.maximum:
            raise ValueError("range")
        return parsed


ENGLISH_FIELD_LABELS = {
    "inference_hardware": "Container acceleration",
    "model_type": "Recognition model",
    "qwen_preset": "Qwen inference preset",
    "gpu_boost_enabled": "NVIDIA memory clock boost",
    "gpu_boost_device": "NVIDIA device index",
    "gpu_boost_memory_clock_mhz": "Memory clock (MHz)",
    "gpu_boost_idle_seconds": "Boost idle time (seconds)",
    "num_threads": "CPU threads",
    "format_num": "Format Chinese numbers",
    "format_spell": "Space between Chinese and English",
    "max_upload_mb": "HTTP upload limit (MB)",
    "max_audio_seconds": "HTTP audio limit (seconds)",
    "task_timeout": "HTTP task timeout (seconds)",
    "max_concurrent_requests": "HTTP concurrent requests",
    "max_pending_requests": "HTTP pending requests",
    "max_websocket_connections": "WebSocket connection limit",
    "max_websocket_task_seconds": "WebSocket recording limit (seconds)",
}


class ServerSettingsScreen(ModalScreen[None]):
    """Edit one server until dismissed. Saving requires its exact revision."""

    BINDINGS = [Binding("escape", "close_editor", show=False)]
    CSS = """
    ServerSettingsScreen { align: center middle; background: #020617 75%; }
    #settings-dialog {
        width: 92%; max-width: 104; height: 92%; padding: 1 2;
        border: round #38bdf8; background: #0f172a;
    }
    #settings-title { color: #7dd3fc; text-style: bold; }
    #settings-endpoint { color: #94a3b8; height: auto; max-height: 2; }
    #settings-help, #settings-status { height: auto; margin-bottom: 1; }
    #settings-status { color: #fbbf24; }
    #settings-fields { height: 1fr; }
    .settings-field {
        height: auto; margin: 0 1 1 0; padding: 0 1;
        border-left: thick #475569; background: #111827;
    }
    .settings-meta { height: auto; color: #94a3b8; }
    .settings-field:focus-within { border-left: thick #38bdf8; }
    #settings-actions {
        height: auto; layout: grid; grid-size: 3; grid-columns: 1fr 1fr 1fr;
    }
    #settings-actions Button { width: 100%; min-width: 0; }
    """

    def __init__(self, api: SettingsApi, endpoint: str, key: str, translator: Translator):
        super().__init__()
        self._api = api
        self._endpoint = normalize_base_url(endpoint)
        self._key = key
        self._t = translator
        self._fields: list[SettingsField] = []
        self._revision: str | None = None
        self._busy = False
        self._reload_required = False

    def compose(self) -> ComposeResult:
        with Vertical(id="settings-dialog"):
            yield Static(self._t("settings_title"), id="settings-title", markup=False)
            yield Static(self._endpoint, id="settings-endpoint", markup=False)
            yield Static(self._t("settings_help"), id="settings-help", markup=False)
            yield Static("", id="settings-status", markup=False)
            yield VerticalScroll(id="settings-fields")
            with Horizontal(id="settings-actions"):
                yield Button(self._t("settings_save"), id="settings-save", variant="primary")
                yield Button(self._t("settings_reload"), id="settings-reload")
                yield Button(self._t("settings_close"), id="settings-close")

    def on_mount(self) -> None:
        self._start_request()

    def _label(self, field: SettingsField) -> str:
        if self._t.locale == "en":
            return ENGLISH_FIELD_LABELS.get(field.key, field.key)
        return field.label

    def _status(self, key: str, **values: object) -> None:
        message = redact_secret(self._t(key, **values), self._key)
        self.query_one("#settings-status", Static).update(message[:1000])

    def _start_request(self, changes: dict[str, object] | None = None) -> None:
        self._busy = True
        self._sync_buttons()
        self.query_one("#settings-fields").disabled = True
        self._status("settings_saving" if changes is not None else "settings_loading")
        self.run_worker(self._request(changes), group="settings", exit_on_error=False)

    async def _request(self, changes: dict[str, object] | None) -> None:
        try:
            if changes is None:
                result = await self._api.settings()
            else:
                assert self._revision is not None
                result = await self._api.save_settings(changes, self._revision)
            await self._render_snapshot(result.payload, saved=changes is not None)
        except ApiError as exc:
            if exc.status == 409:
                self._reload_required = True
                self._status("settings_conflict")
            elif exc.status == 401:
                self._status("settings_auth")
            elif exc.status == 404:
                self._status("settings_unsupported")
            elif changes is not None and (exc.status is None or exc.status >= 500):
                self._reload_required = True
                self._status("settings_uncertain")
            else:
                self._status("settings_error", detail=str(exc))
        except (ValueError, TypeError):
            if changes is not None:
                self._reload_required = True
                self._status("settings_uncertain")
            else:
                self._status("settings_invalid_response")
        finally:
            if self.is_mounted:
                self._busy = False
                self.query_one("#settings-fields").disabled = False
                self._sync_buttons()

    async def _render_snapshot(self, payload: dict[str, object], *, saved: bool) -> None:
        panel = self.query_one("#settings-fields", VerticalScroll)
        enabled, revision, raw_fields = (
            payload.get("enabled"), payload.get("revision"), payload.get("fields")
        )
        if enabled is False:
            self._revision, self._fields = None, []
            self._reload_required = False
            await panel.remove_children()
            self._status("settings_disabled")
            return

        if enabled is not True or not isinstance(revision, str) or not revision or not isinstance(raw_fields, list):
            raise ValueError("invalid settings snapshot")
        fields = [SettingsField.from_payload(item) for item in raw_fields]
        if len({field.key for field in fields}) != len(fields):
            raise ValueError("duplicate settings fields")

        widgets = [self._field_widget(index, field) for index, field in enumerate(fields)]
        await panel.remove_children()
        if widgets:
            await panel.mount(*widgets)
        panel.scroll_home(animate=False)
        self._revision, self._fields = revision, fields
        self._reload_required = False
        if payload.get("restart_required"):
            self._status("settings_saved_restart" if saved else "settings_restart")
        else:
            self._status("settings_saved" if saved else "settings_loaded")

    def _field_widget(self, index: int, field: SettingsField) -> Vertical:
        def display(value: object) -> str:
            if value is None:
                return self._t("settings_inherit")
            if type(value) is bool:
                return self._t("settings_on" if value else "settings_off")
            return str(value)

        id_value = f"settings-value-{index}"
        if field.kind in ("integer", "number"):
            widget = Input(
                "" if field.saved is None else str(field.saved),
                placeholder=self._t("settings_inherit"), disabled=field.locked,
                max_length=40, id=id_value,
            )
        else:
            options = [(self._t("settings_inherit"), None)]
            if field.kind == "boolean":
                options.extend([(self._t("settings_on"), True), (self._t("settings_off"), False)])
            else:
                options.extend((choice, choice) for choice in field.choices)
            widget = Select(options, value=field.saved, allow_blank=False, disabled=field.locked, id=id_value)

        source = self._t(f"settings_source_{field.source}") if field.source in (
            "default", "saved", "environment"
        ) else field.source
        details = self._t("settings_values", active=display(field.effective), next_value=display(field.next_value), source=source)
        if field.locked:
            details += "\n" + self._t("settings_locked", name=field.environment)
        elif field.minimum is not None and field.maximum is not None:
            details += "\n" + self._t("settings_range", lower=field.minimum, upper=field.maximum)
        if field.description and self._t.locale == "zh-Hant":
            details += "\n" + field.description
        return Vertical(
            Label(self._label(field), markup=False), Static(details, classes="settings-meta", markup=False),
            widget, classes="settings-field",
        )

    def _read_changes(self, *, validate: bool) -> dict[str, object]:
        changes = {}
        for index, field in enumerate(self._fields):
            if field.locked:
                continue
            control = self.query_one(f"#settings-value-{index}")
            if isinstance(control, Input):
                try:
                    value = field.parse_number(control.value)
                except ValueError:
                    if validate:
                        self._status("settings_bad_number", name=self._label(field))
                        control.focus()
                        raise
                    value = control.value
            else:
                assert isinstance(control, Select)
                value = control.value
            if value != field.saved:
                changes[field.key] = value
        return changes

    def _sync_buttons(self) -> None:
        dirty = bool(self._read_changes(validate=False))
        self.query_one("#settings-save", Button).disabled = (
            self._busy or not dirty or self._revision is None or self._reload_required
        )
        reload_button = self.query_one("#settings-reload", Button)
        reload_button.disabled = self._busy
        reload_button.label = self._t("settings_discard_reload" if dirty else "settings_reload")
        close = self.query_one("#settings-close", Button)
        close.disabled = self._busy
        close.label = self._t("settings_discard_close" if dirty else "settings_close")

    @on(Input.Changed)
    @on(Select.Changed)
    def update_draft(self) -> None:
        if not self._busy:
            self._sync_buttons()

    @on(Button.Pressed, "#settings-save")
    def save_changes(self) -> None:
        if self._busy or self._reload_required or self._revision is None:
            return
        try:
            changes = self._read_changes(validate=True)
        except ValueError:
            return
        if changes:
            self._start_request(changes)

    @on(Button.Pressed, "#settings-reload")
    def reload_settings(self) -> None:
        if not self._busy:
            self._start_request()

    @on(Button.Pressed, "#settings-close")
    def close_button(self) -> None:
        if not self._busy:
            self.dismiss(None)

    def action_close_editor(self) -> None:
        if self._busy:
            return
        if self._read_changes(validate=False):
            self._status("settings_unsaved")
            return
        self.dismiss(None)
