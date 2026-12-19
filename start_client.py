# coding: utf-8
from __future__ import annotations

import sys


def _tolerate_unencodable_output() -> None:
    """輸出導向舊式 code page（例如 cp1252）時，中文狀態訊息不可讓程式崩潰。

    凍結版不採用 PYTHONIOENCODING／PYTHONUTF8，因此在 import core 之前比照
    core/__init__.py 保留原編碼，只把無法編碼的字元改為跳脫序列。
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="backslashreplace")
            except (AttributeError, OSError, ValueError):
                pass


IMPORT_CONFIG_ARGUMENT = "--import-config"


def _import_config(old_root: str) -> int:
    """Import a profile or migrate a trusted old client installation."""
    from pathlib import Path
    from fork_client.settings import (
        SettingsError, import_legacy_profile, read_import, save_profile_changes, settings_path,
    )

    try:
        source = Path(old_root).expanduser()
        if source.is_dir():
            profile = import_legacy_profile(source)
        else:
            _, imported = read_import(source)
            profile = save_profile_changes(imported, settings_path())
    except (SettingsError, OSError) as exc:
        print(f"匯入設定失敗：{exc}", file=sys.stderr)
        return 2
    print(f"已匯入 {len(profile)} 項設定至 {settings_path()}")
    return 0


def main(argv: list[str] | None = None) -> int | None:
    selected_args = sys.argv[1:] if argv is None else argv
    _tolerate_unencodable_output()
    if selected_args == ["--artifact-self-check"]:
        from artifact_self_check import run_artifact_self_check

        return run_artifact_self_check("client")

    if selected_args == ["--settings"]:
        from fork_client.settings_ui import run_settings

        run_settings()
        return 0

    if len(selected_args) == 2 and selected_args[0] == IMPORT_CONFIG_ARGUMENT:
        return _import_config(selected_args[1])

    from fork_client.autostart import AUTOSTART_ARGUMENT
    from fork_client.instance import (
        ClientInstance, RESTART_WAIT_ARGUMENT, RESTART_WAIT_SECONDS,
        SETTINGS_FROM_CLIENT_ARGUMENT, SETTINGS_RESTART_EXIT_CODE, report_status,
    )

    if selected_args[:2] == ["--settings", SETTINGS_FROM_CLIENT_ARGUMENT] and len(selected_args) <= 3:
        from fork_client.settings_ui import open_settings

        # 由執行中 Client 的托盤開啟；以結束代碼要求該 Client 自行重新啟動。
        window = open_settings(from_client=True, **({"section": selected_args[2]} if len(selected_args) == 3 else {}))
        return SETTINGS_RESTART_EXIT_CODE if window.restart_requested else 0

    if selected_args == ["--status"]:
        return report_status()
    restart = selected_args == [RESTART_WAIT_ARGUMENT]
    autostart = selected_args == [AUTOSTART_ARGUMENT]
    if restart or autostart:
        selected_args = []
    if autostart:
        _hide_console_for_autostart()
    # 在首次設定、logger、音訊與快捷鍵 import 之前取得鎖。檔案轉錄不占用麥克風鎖。
    instance = ClientInstance() if not selected_args else None
    try:
        if instance is not None:
            try:
                acquired = instance.acquire(RESTART_WAIT_SECONDS if restart else 0)
            except OSError as exc:
                print(f"無法取得 CapsWriter Client 執行鎖：{exc}", file=sys.stderr)
                return 2
            if not acquired:
                print(f"CapsWriter Client 已在執行，PID={instance.owner().get('pid', '未知')}；請使用現有托盤圖示。")
                return 1 if restart else 0
        return _run_client(selected_args)
    finally:
        if instance is not None:
            instance.release()


def _hide_console_for_autostart() -> None:
    """登入啟動時立即隱藏主控台；只在托盤可作為操作入口時才隱藏。"""
    from config_client import ClientConfig
    from fork_client.settings import SettingsError, initialize_profile

    try:
        enabled = initialize_profile(persist=False).get("enable_tray", ClientConfig.enable_tray)
    except SettingsError:
        return
    if enabled:
        from fork_client.console_window import hide_console

        hide_console()


def _run_client(selected_args: list[str]) -> int | None:
    from fork_client.settings import SettingsError, apply_overrides, initialize_profile, settings_path
    from config_client import ClientConfig

    # First-run Windows setup precedes imports that initialize hooks/audio.
    try:
        if sys.platform == "win32" and not selected_args and not settings_path().exists():
            profile = initialize_profile(persist=False)
            if profile["addr"] in ("127.0.0.1", "localhost", "::1"):
                from fork_client.settings_ui import run_settings

                if not run_settings(first_run=True):
                    return 0
        initialize_profile()
        apply_overrides(ClientConfig)
    except (SettingsError, OSError) as exc:
        print(f"Client 設定無效：{exc}\n請執行 start_client.py --settings 修正設定。", file=sys.stderr)
        return 2

    from core.client import CapsWriterClient

    # 直接实例化并启动门面类即可；环境初始化职责已下放至 CapsWriterClient。
    CapsWriterClient().start(selected_args)

if __name__ == "__main__":
    status = main()
    if status is not None:
        raise SystemExit(status)
