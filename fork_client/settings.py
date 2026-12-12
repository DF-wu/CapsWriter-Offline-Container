"""Atomic Windows client profiles. Importing this module does not initialize devices."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import tempfile

from .devices import valid_input_device
from .roles import RoleConfig
from .shortcut_keys import normalize_shortcut
from config_client import ClientConfig
from audio_segment_limits import (
    MAX_LANGUAGE_CHARS, MAX_SEGMENT_OVERLAP_SECONDS, MAX_TASK_AUDIO_SECONDS, MIN_SEGMENT_DURATION_SECONDS,
    is_segment_sample_aligned,
)


VERSION = 2
MAX_PROFILE_BYTES = 2 * 1024 * 1024
DEFAULTS = {key: copy.deepcopy(value) for key, value in vars(ClientConfig).items() if not key.startswith("_")}
TEXT_ASSETS = {"hotwords": "hot.txt", "replacement_rules": "hot-rule.txt"}
FIELDS = set(DEFAULTS) | set(TEXT_ASSETS) | {"roles"}
BOOLEAN_FIELDS = {key for key, value in DEFAULTS.items() if type(value) is bool}
ROLE_DEFAULTS = {
    key: value for key, value in vars(RoleConfig()).items() if key != "module_name"
}


class SettingsError(ValueError):
    def __init__(self, errors: dict[str, str]):
        self.errors = errors
        super().__init__("；".join(f"{key}: {value}" for key, value in errors.items()))


def settings_path() -> Path:
    explicit = os.environ.get("CAPSWRITER_CLIENT_SETTINGS")
    if explicit:
        return Path(explicit).expanduser().resolve()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")))
    return base / "CapsWriter" / "client-settings.json"


def _valid_host(value: object) -> bool:
    if not isinstance(value, str) or not value or value != value.strip():
        return False
    bracketed = value.startswith("[") and value.endswith("]")
    host = value[1:-1] if bracketed else value
    try:
        address = ipaddress.ip_address(host)
        return not bracketed or address.version == 6
    except ValueError:
        return not bracketed and len(host) <= 253 and all(
            re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", part)
            for part in host.rstrip(".").split(".")
        )


def _number(value, minimum, maximum) -> bool:
    return type(value) in (int, float) and minimum <= value <= maximum


def _validate_advanced(key: str, value) -> str | None:
    if key in TEXT_ASSETS:
        return None if isinstance(value, str) and len(value) <= 200_000 else "請輸入 20 萬字元以內的文字"
    if key == "roles":
        if not isinstance(value, dict) or len(value) > 128:
            return "請使用角色名稱對應設定物件的 JSON，最多 128 個角色"
        for name, role in value.items():
            if not isinstance(name, str) or not name.strip() or len(name) > 200 or not isinstance(role, dict):
                return "角色名稱或設定格式無效"
            for field, setting in role.items():
                default = ROLE_DEFAULTS.get(field)
                if isinstance(default, float):
                    valid = _number(setting, -1e9, 1e9)
                else:
                    valid = default is not None and type(setting) is type(default)
                if not valid:
                    return f"角色的 {field} 格式無效"
        return None
    if key in ("paste_apps", "trash_punc_apps"):
        return None if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value) else "請使用應用程式名稱清單"
    if key in ("enter_apps", "udp_broadcast_targets"):
        if not isinstance(value, (list, tuple)):
            return "請使用成對的值組成清單"
        for pair in value:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not isinstance(pair[0], str):
                return "清單項目必須包含名稱和數值"
            if key == "enter_apps" and not _number(pair[1], 0, 3600):
                return "等待時間須介於 0–3600 秒"
            if key == "udp_broadcast_targets" and (not _valid_host(pair[0]) or type(pair[1]) is not int or not 1 <= pair[1] <= 65535):
                return "請輸入主機和有效的 UDP 連接埠"
        return None
    if key in ("mic_seg_duration", "file_seg_duration"):
        return None if _number(value, MIN_SEGMENT_DURATION_SECONDS, MAX_TASK_AUDIO_SECONDS) else "分段須為 1–64 秒"
    if key in ("mic_seg_overlap", "file_seg_overlap"):
        return None if _number(value, 0, MAX_SEGMENT_OVERLAP_SECONDS) else "重疊須為 0–8 秒"
    if key in ("hot_thresh", "hot_similar"):
        return None if _number(value, 0, 1) else "請填 0–1 的數值"
    if key == "audio_name_len":
        return None if type(value) is int and 0 <= value <= 200 else "請填 0–200 的整數"
    if key == "udp_control_addr":
        return None if _valid_host(value) else "請輸入 IP 或主機名稱"
    if key == "udp_control_port":
        return None if type(value) is int and 1 <= value <= 65535 else "連接埠必須介於 1–65535"
    if key == "log_level":
        return None if value in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL") else "請輸入有效的記錄層級"
    if key in ("llm_stop_key", "trash_punc"):
        return None if isinstance(value, str) and len(value) <= 200 else "請輸入 200 字元以內的文字"
    return None


def validate(overrides: object, *, full_profile: bool = False) -> dict:
    if not isinstance(overrides, dict):
        raise SettingsError({"settings": "設定必須是 JSON 物件"})
    errors = {}
    normalized = copy.deepcopy(overrides)
    for key, value in overrides.items():
        if key not in FIELDS:
            errors[key] = "不支援的客戶端設定"
        elif key in BOOLEAN_FIELDS and type(value) is not bool:
            errors[key] = "請使用 true 或 false"
        elif key == "addr" and not _valid_host(value):
            errors[key] = "請填主機名稱或 IP，例如 192.168.1.20 或 nas.local；不要包含 ws://、連接埠或路徑"
        elif key == "port":
            if (type(value) not in (int, str) or not str(value).isascii()
                    or not 1 <= len(str(value)) <= 5
                    or not str(value).isdigit() or not 1 <= int(value) <= 65535):
                errors[key] = "連接埠必須是 1–65535 的整數"
            else:
                normalized[key] = str(value)
        elif key == "threshold":
            if type(value) not in (int, float) or not 0 <= value <= 5 or not math.isfinite(value):
                errors[key] = "請填 0–5 秒的數字"
        elif key == "trash_punc_thresh":
            if type(value) is not int or not 0 <= value <= 1000:
                errors[key] = "請填 0–1000 的整數；0 表示不依短句移除標點"
        elif key == "input_device":
            if not valid_input_device(value):
                errors[key] = "請選擇麥克風名稱與音訊介面；null 使用系統預設裝置"
        elif key == "traditional_locale" and value not in ("zh-hant", "zh-tw", "zh-hk"):
            errors[key] = "請選 zh-hant、zh-tw 或 zh-hk"
        elif key in ("context", "language"):
            limit = 4000 if key == "context" else MAX_LANGUAGE_CHARS
            if not isinstance(value, str) or len(value) > limit:
                errors[key] = f"請填入不超過 {limit} 個字元的文字"
            elif key == "language" and not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", value):
                errors[key] = "請填語言代碼，例如 auto、chinese、english"
        elif key == "shortcuts":
            if not isinstance(value, list) or not 1 <= len(value) <= 16:
                errors[key] = "請設定 1–16 個快捷鍵"
                continue
            seen = set()
            for index, shortcut in enumerate(value):
                if not isinstance(shortcut, dict) or set(shortcut) != {"key", "type", "suppress", "hold_mode", "enabled"}:
                    errors[key] = "每個快捷鍵需包含 key、type、suppress、hold_mode、enabled"
                    break
                button, kind = shortcut["key"], shortcut["type"]
                if not isinstance(button, str) or kind not in ("keyboard", "mouse"):
                    errors[key] = "快捷鍵類型或名稱無效"
                    break
                try:
                    button = normalize_shortcut(button) if kind == "keyboard" else button
                    valid = button in ("x1", "x2") if kind == "mouse" else button not in ("x1", "x2")
                except ValueError:
                    valid = False
                if not valid or any(type(shortcut[k]) is not bool for k in ("suppress", "hold_mode", "enabled")):
                    errors[key] = "請使用按鍵或以 + 連接的組合，例如 `+1、f1+f2+f3、f13；滑鼠使用 x1／x2。開關需為布林值"
                    break
                normalized[key][index]["key"] = button
                identity = (kind, button)
                if identity in seen:
                    errors[key] = "快捷鍵不可重複"
                    break
                seen.add(identity)
            if not errors.get(key) and not any(item["enabled"] for item in value):
                errors[key] = "至少需啟用一個快捷鍵"
        else:
            error = _validate_advanced(key, value)
            if error:
                errors[key] = error
    for prefix in ("mic", "file"):
        length, overlap = f"{prefix}_seg_duration", f"{prefix}_seg_overlap"
        if (not full_profile and not (length in normalized and overlap in normalized)) or length in errors or overlap in errors:
            continue
        duration = normalized.get(length, DEFAULTS[length])
        seconds_overlap = normalized.get(overlap, DEFAULTS[overlap])
        if seconds_overlap >= duration:
            errors[overlap] = "重疊秒數須小於分段秒數"
        elif duration + seconds_overlap > MAX_TASK_AUDIO_SECONDS:
            errors[length] = "分段及重疊合計不得超過 64 秒"
        elif not (is_segment_sample_aligned(duration) and is_segment_sample_aligned(duration + seconds_overlap)):
            errors[length] = "分段和重疊須對齊 16 kHz 音訊取樣點，可使用小數三位以內的秒數"
    if errors:
        raise SettingsError(errors)
    return normalized


def _read_profile(path: Path) -> tuple[int, dict]:
    try:
        with path.open("rb") as source:
            contents = source.read(MAX_PROFILE_BYTES + 1)
        if len(contents) > MAX_PROFILE_BYTES:
            raise ValueError("設定檔不可超過 2 MiB")
        data = json.loads(contents.decode("utf-8-sig"))
        if (not isinstance(data, dict) or set(data) != {"version", "overrides"}
                or type(data["version"]) is not int or data["version"] not in (1, VERSION)):
            raise ValueError("支援版本 1 和版本 2 的 CapsWriter JSON 設定")
        return data["version"], validate(data["overrides"])
    except FileNotFoundError:
        raise
    except SettingsError:
        raise
    except (OSError, ValueError, RecursionError) as exc:
        raise SettingsError({"settings": f"無法讀取 {path}：{exc}"}) from exc


def load_overrides(path: Path | None = None) -> dict:
    path = settings_path() if path is None else Path(path)
    try:
        return _read_profile(path)[1]
    except FileNotFoundError:
        return {}


@contextmanager
def _settings_lock(path: Path):
    """Use a persistent sidecar: replacing/deleting a locked inode breaks exclusion."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            if lock.seek(0, os.SEEK_END) == 0:
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def save_overrides(overrides: dict, path: Path | None = None) -> None:
    """Replace all overrides (including explicit reset) under the writer lock."""
    normalized = validate(overrides)
    path = settings_path() if path is None else Path(path)
    with _settings_lock(path):
        _write_overrides(normalized, path)


def update_overrides(changes: dict, path: Path | None = None) -> dict:
    """Merge only edited fields into the latest file; last edit to a field wins."""
    normalized = validate(changes)
    path = settings_path() if path is None else Path(path)
    with _settings_lock(path):
        current = load_overrides(path)
        current.update(normalized)
        _write_overrides(validate(current), path)
    return current


def save_profile_changes(changes: dict, path: Path) -> dict:
    changes = validate(changes)
    with _settings_lock(path):
        current = initialize_profile(path, persist=False)
        for name, role in changes.get("roles", {}).items():
            previous = current.get("roles", {}).get(name, {})
            same_endpoint = all(
                role.get(field, ROLE_DEFAULTS[field]) == previous.get(field, ROLE_DEFAULTS[field])
                for field in ("provider", "api_url")
            )
            if "api_key" not in role and "api_key" in previous and same_endpoint:
                role["api_key"] = previous["api_key"]
        current = validate({**current, **changes})
        _write_overrides(current, path)
        return current


def _write_overrides(normalized: dict, path: Path) -> None:
    validate(normalized, full_profile=True)
    try:
        contents = json.dumps({"version": VERSION, "overrides": normalized},
                              ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if len(contents.encode("utf-8")) > MAX_PROFILE_BYTES:
            raise ValueError("設定檔不可超過 2 MiB")
    except (ValueError, TypeError, RecursionError) as exc:
        raise SettingsError({"settings": str(exc)}) from exc
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as output:
            temporary = Path(output.name)
            output.write(contents)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def effective_settings(config, overrides: dict) -> dict:
    base = {key: copy.deepcopy(getattr(config, key, value)) for key, value in sorted(DEFAULTS.items())}
    base.update({"hotwords": "", "replacement_rules": "", "roles": {}})
    base.update(validate(overrides))
    return base


def _legacy_values(root: Path, user: Path | None, *, include_root_config: bool = False) -> dict:
    """Read settings from the trusted local installation during migration."""
    from user_config import UserConfigError, _load_module, _overlays_suppressed

    values = {}
    config_files = [root / "config_client.py"] if include_root_config else []
    if user is not None:
        config_files.append(user / "config_client.py")
    try:
        with _overlays_suppressed():
            for file in config_files:
                if file.is_file():
                    module = _load_module(file, "_capswriter_legacy_client")
                    config = getattr(module, "ClientConfig", None)
                    if config is not None:
                        values.update({key: value for key, value in vars(config).items() if key in DEFAULTS})
        for key, name in TEXT_ASSETS.items():
            file = user / name if user is not None else root / name
            if user is not None and not file.is_file():
                file = root / name
            values[key] = file.read_text(encoding="utf-8-sig") if file.is_file() else ""

        role_files: dict[str, Path] = {}
        role_dirs = [root / "LLM"]
        if user is not None:
            role_dirs.append(user / "LLM")
        for folder in role_dirs:
            role_files.update({file.stem: file for file in folder.glob("*.py") if file.stem != "__init__"})
        roles = values["roles"] = {}
        for name, file in sorted(role_files.items()):
            role = _load_module(file, "_capswriter_legacy_role")
            if hasattr(role, "provider") and hasattr(role, "model"):
                roles[name] = {key: getattr(role, key) for key in ROLE_DEFAULTS if hasattr(role, key)}
    except (UserConfigError, OSError, UnicodeError) as exc:
        raise SettingsError({"settings": f"讀取舊版設定失敗：{exc}"}) from exc
    return values


def initialize_profile(path: Path | None = None, *, persist: bool = True) -> dict:
    from user_config import program_root, user_dir

    path = settings_path() if path is None else Path(path)

    def read_or_migrate():
        try:
            version, current = _read_profile(path)
            if version == VERSION:
                return current, False
        except FileNotFoundError:
            current = {}
        legacy = _legacy_values(program_root(), user_dir())
        return validate({**DEFAULTS, **legacy, **current}), True

    if not persist:
        return read_or_migrate()[0]
    # Read an existing v2 profile without touching the sidecar on startup.
    try:
        version, current = _read_profile(path)
        if version == VERSION:
            return current
    except FileNotFoundError:
        pass
    with _settings_lock(path):
        profile, migrated = read_or_migrate()
        if migrated:
            _write_overrides(profile, path)
    return profile


def reset_profile(path: Path | None = None) -> dict:
    from user_config import program_root

    root = program_root()
    values = validate({**DEFAULTS, **_legacy_values(root, None)})
    save_overrides(values, path)
    return values


def read_import(path: Path) -> tuple[int, dict]:
    try:
        return _read_profile(path)
    except FileNotFoundError as exc:
        raise SettingsError({"settings": "找不到要匯入的設定檔"}) from exc


def import_legacy_profile(old_root: Path, path: Path | None = None) -> dict:
    from user_config import program_root

    root = Path(old_root).expanduser().resolve()
    if root == program_root() or not (root / "config_client.py").is_file():
        raise SettingsError({"settings": "請指定包含 config_client.py 的舊版 CapsWriter 資料夾"})
    values = _legacy_values(root, root / "user", include_root_config=True)
    profile = validate({**DEFAULTS, **values})
    save_overrides(profile, path)
    return profile


def apply_overrides(config, path: Path | None = None) -> dict:
    overrides = validate(load_overrides(path), full_profile=True)
    for key, value in overrides.items():
        setattr(config, key, copy.deepcopy(value))
    return overrides


def websocket_url(addr: str, port: str | int) -> str:
    values = validate({"addr": addr, "port": port})
    host = values["addr"]
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"ws://{host}:{values['port']}"


def server_websocket(addr: str, port: str | int, *, max_size: int = 1024 * 1024):
    """Open one settings-test connection to the configured dictation endpoint."""
    import inspect
    import websockets

    kwargs = {
        "open_timeout": 4, "close_timeout": 1, "subprotocols": ["binary"],
        "max_size": max_size, "max_queue": 4,
    }
    if "proxy" in inspect.signature(websockets.connect).parameters:
        kwargs["proxy"] = None
    return websockets.connect(websocket_url(addr, port), **kwargs)


async def probe_connection(addr: str, port: str | int) -> None:
    """Verify a WebSocket handshake, without sending any microphone data."""
    import asyncio

    async def connect():
        async with server_websocket(addr, port, max_size=1024):
            pass

    await asyncio.wait_for(connect(), timeout=6)
