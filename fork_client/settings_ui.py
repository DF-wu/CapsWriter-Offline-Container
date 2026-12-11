"""Native daily settings editor; runs in its own process, never the tray thread."""
from __future__ import annotations

import asyncio
import copy
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from .autostart import Autostart, UNSUPPORTED
from .devices import device_label, input_device_choices
from .practice import DiagnosticError, SAMPLE_SECONDS, microphone_sample, replay_sample, transcribe_sample
from .shortcut_capture import ShortcutCapture
from user_config import user_dir
from .theme import BACKGROUND, BORDER, INK, SURFACE, FONT, configure
from .settings import (
    SettingsError, effective_settings, initialize_profile, probe_connection,
    DEFAULTS, read_import, reset_profile, save_overrides, save_profile_changes, settings_path, validate, websocket_url,
)


class Navigation(ttk.Frame):
    def __init__(self, parent, styled):
        super().__init__(parent)
        self.sidebar = ttk.Frame(self, style="CW.Nav.TFrame", padding=12)
        self.sidebar.pack(side="left", fill="y")
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0)
        if styled:
            self.canvas.configure(background=BACKGROUND)
        self.scrollbar = ttk.Scrollbar(self, command=self.canvas.yview)
        self.scrollbar.pack(side="right", fill="y")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.body = self.canvas.create_window(0, 0, anchor="nw")
        self.canvas.bind("<Configure>", self.resize)
        self.buttons = {}
        self.selected = None

    def add(self, page, *, text):
        button = ttk.Button(self.sidebar, text=text, width=15, style="CW.Nav.TButton",
                            command=lambda: self.select(page))
        button.pack(fill="x", pady=2)
        page.bind("<Configure>", self.resize)
        self.buttons[page] = button

    def resize(self, _event=None):
        if self.selected is None:
            return
        self.canvas.itemconfigure(self.body, width=self.canvas.winfo_width())
        self.canvas.configure(scrollregion=self.canvas.bbox(self.body))

    def select(self, page=None):
        if page is None:
            return str(self.selected)
        if page not in self.buttons:
            return
        if self.selected is not None:
            self.buttons[self.selected].configure(style="CW.Nav.TButton")
        self.selected = page
        self.buttons[page].configure(style="CW.Selected.TButton")
        self.canvas.itemconfigure(self.body, window=page)
        self.canvas.yview_moveto(0)
        self.resize()
        self.event_generate("<<NotebookTabChanged>>")

    def wheel(self, event):
        if isinstance(event.widget, (tk.Text, ttk.Treeview, ttk.Combobox)):
            return None
        direction = -1 if event.num == 4 or event.delta > 0 else 1
        self.canvas.yview_scroll(direction * 3, "units")
        return "break"


class SettingsWindow:
    def __init__(
        self, root: tk.Tk, config, from_client: bool = False,
        autostart: Autostart | None = None, *, first_run: bool = False, section: str | None = None,
    ):
        self.root = root
        self.config = config
        self.path = settings_path()
        self.from_client = from_client
        self.autostart = Autostart() if autostart is None else autostart
        self.autostart_dirty = False
        self.restart_requested = False
        self.saved = False
        self.pending = queue.Queue()
        self.practice_cancel = None
        self.practice_peak = 0.0
        self.connection_probe = None
        self.closed = False
        self.widgets = {}
        self.variables = {}
        self.errors = {}
        self.touched = set()
        self.device_choices = {}
        self.shortcut_draft_dirty = False
        self.capture_dialog = None
        self.cancel_capture = None
        self.read_error = None
        self.imported_fields = set()
        self.profile_texts = {}
        self.import_draft = {}
        try:
            self.overrides = initialize_profile(self.path, persist=False)
        except (SettingsError, OSError) as exc:
            self.overrides = {}
            self.read_error = str(exc)
        self.effective = effective_settings(config, self.overrides)
        self.shortcuts = copy.deepcopy(self.effective["shortcuts"])
        self.styled = configure(root)
        root.title("CapsWriter 控制中心")
        root.geometry("900x680")
        root.minsize(760, 550)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _event: self.close())
        primary_action = self.save_and_close if first_run else self.save
        root.bind("<Control-s>", lambda _event: primary_action())
        header = ttk.Frame(root, padding=(20, 12))
        header.pack(fill="x")
        ttk.Label(header, text="CapsWriter", style="CW.Title.TLabel").pack(side="left")
        self.link_state = tk.StringVar(value="○ 尚未測試連線")
        ttk.Label(header, textvariable=self.link_state, style="CW.Muted.TLabel").pack(side="right")
        ttk.Separator(root).pack(fill="x")
        self.status = tk.StringVar(value="變更會在 Client 重啟後生效。")
        self.notebook = Navigation(root, self.styled)
        self.notebook.pack(fill="both", expand=True)
        self.pages = {}
        labels = {
            "試講與檢查": "快速開始", "連線": "連線與辨識", "錄音與快捷鍵": "錄音與快捷鍵",
            "輸出": "輸出與熱詞", "啟動與系統": "系統", "設定來源": "設定檔",
        }
        for index, (name, label) in enumerate(labels.items(), 1):
            page = ttk.Frame(self.notebook.canvas, padding=20)
            page.columnconfigure(1, weight=1)
            self.notebook.add(page, text=label)
            self.pages[name] = page
            root.bind(f"<Control-Key-{index}>", lambda _event, target=page: self.notebook.select(target))
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            root.bind(event, self.notebook.wheel, add="+")
        self.practice_page()
        self.connection_page()
        self.recording_page()
        self.output_page()
        self.system_page()
        self.sources_page()
        self.notebook.bind("<<NotebookTabChanged>>", self.update_practice_summary)
        for key in ("addr", "port", "input_device", "language", "context"):
            self.variables[key].trace_add("write", self.invalidate_practice)
        for key in ("addr", "port"):
            self.variables[key].trace_add("write", self.invalidate_connection)
        ttk.Separator(root).pack(fill="x")
        footer = ttk.Frame(root, padding=(20, 10))
        footer.pack(fill="x")
        ttk.Label(footer, textvariable=self.status, wraplength=700, style="CW.Muted.TLabel").pack(fill="x", pady=(0, 8))
        actions = ttk.Frame(footer)
        actions.pack(fill="x")
        ttk.Button(actions, text="還原預設…", command=self.reset).pack(side="left")
        ttk.Button(actions, text="關閉", command=self.close).pack(side="right")
        if from_client:
            # 由執行中 Client 開啟時，一次完成儲存與重新啟動，不必再回到托盤操作。
            ttk.Button(actions, text="儲存並重新啟動", command=self.save_and_restart,
                       style="CW.Primary.TButton").pack(side="right", padx=(0, 8))
        save_label = "儲存並啟動  Ctrl+S" if first_run else "儲存設定  Ctrl+S"
        ttk.Button(actions, text=save_label, command=primary_action,
                   style="TButton" if from_client else "CW.Primary.TButton").pack(side="right", padx=8)
        self.poll_after_id = root.after(100, self.poll)
        root.bind("<Destroy>", self.cancel_pending_work, add="+")
        if self.read_error:
            self.link_state.set("✕ 設定檔無法讀取")
            self.status.set(f"{self.read_error}。可匯入備份或還原預設。")
        elif first_run:
            self.status.set("可先試講，再儲存設定並啟動 CapsWriter。")
        self.update_practice_summary()
        self.notebook.select(self.pages.get(section, self.pages["試講與檢查"]))
        if section is None:
            self.practice_button.focus_set()

    def heading(self, page, title, *, row=0):
        ttk.Label(page, text=title, style="CW.Heading.TLabel").grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(0, 14),
        )

    def practice_page(self):
        page = self.pages["試講與檢查"]
        self.heading(page, "快速開始")
        page.columnconfigure(0, weight=1)
        page.rowconfigure(6, weight=1)
        self.practice_summary = tk.StringVar()
        ttk.Label(page, textvariable=self.practice_summary, wraplength=620, justify="left").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(0, 10),
        )
        links = ttk.Frame(page)
        links.grid(row=2, column=0, columnspan=2, sticky="w", pady=(0, 14))
        ttk.Button(links, text="測試連線", command=self.test_connection).pack(side="left", padx=(0, 8))
        for label, tab in (("設定伺服器", "連線"), ("選擇麥克風與快捷鍵", "錄音與快捷鍵"), ("調整上屏格式", "輸出")):
            ttk.Button(links, text=label, command=lambda name=tab: self.notebook.select(self.pages[name])).pack(
                side="left", padx=(0, 8),
            )
        ttk.Label(
            page, text="按下試講後，請說「這是 CapsWriter 的語音輸入測試」。會以目前畫面上的設定將四秒錄音送至上述伺服器。",
            wraplength=620, justify="left",
        ).grid(row=3, column=0, columnspan=2, sticky="w")
        actions = ttk.Frame(page)
        actions.grid(row=4, column=0, columnspan=2, sticky="w", pady=8)
        self.practice_button = ttk.Button(actions, text="開始試講（4 秒）", command=self.start_practice,
                                          style="CW.Primary.TButton")
        self.practice_button.pack(side="left", padx=(0, 8))
        self.microphone_button = ttk.Button(
            actions, text="只測麥克風", command=lambda: self.start_practice(microphone_only=True),
        )
        self.microphone_button.pack(side="left", padx=(0, 8))
        self.practice_stop = ttk.Button(actions, text="停止", command=self.stop_practice, state="disabled")
        self.practice_stop.pack(side="left")
        self.replay_microphone = tk.BooleanVar(value=False)
        self.replay_check = ttk.Checkbutton(
            actions, text="只測麥克風時在本機回放", variable=self.replay_microphone,
        )
        self.replay_check.pack(side="left", padx=8)
        self.volume_text = tk.StringVar(value="麥克風音量 0%")
        ttk.Label(page, textvariable=self.volume_text, style="CW.Muted.TLabel").grid(row=5, column=0, sticky="w")
        self.practice_level = tk.DoubleVar()
        ttk.Progressbar(page, variable=self.practice_level, maximum=100).grid(
            row=6, column=0, columnspan=2, sticky="ew", pady=(2, 10),
        )
        result = ttk.LabelFrame(page, text="試講結果", padding=8)
        result.grid(row=7, column=0, columnspan=2, sticky="nsew")
        controls = ttk.Frame(result)
        controls.pack(side="bottom", fill="x", pady=(6, 0))
        ttk.Button(controls, text="複製試講結果", command=self.copy_practice_result).pack(side="right")
        scrollbar = ttk.Scrollbar(result)
        scrollbar.pack(side="right", fill="y")
        self.practice_text = tk.Text(result, height=4, width=40, wrap="word", yscrollcommand=scrollbar.set)
        if self.styled:
            self.practice_text.configure(background=SURFACE, foreground=INK, font=(FONT, 10),
                                         relief="flat", padx=8, pady=8, highlightbackground=BORDER,
                                         highlightcolor="#1F5FBF", highlightthickness=1)
        self.practice_text.pack(side="left", fill="both", expand=True)
        scrollbar.configure(command=self.practice_text.yview)
        self.practice_status = tk.StringVar(value="試講結果會直接顯示於此，可編輯或選取複製。")
        ttk.Label(page, textvariable=self.practice_status, wraplength=620, justify="left").grid(
            row=8, column=0, columnspan=2, sticky="w", pady=(8, 0),
        )

    def copy_practice_result(self):
        text = self.practice_text.get("1.0", "end-1c")
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.practice_status.set("已複製試講結果。")

    def update_practice_summary(self, _event=None):
        host = self.variables["addr"].get().strip()
        port = self.variables["port"].get().strip()
        microphone = self.variables["input_device"].get().strip() or "系統預設麥克風"
        shortcut = next((item for item in self.shortcuts if item["enabled"]), None)
        if shortcut is None:
            instructions = "請啟用至少一個聽寫快捷鍵。"
        else:
            label = {"caps_lock": "Caps Lock", "x1": "滑鼠側鍵 X1", "x2": "滑鼠側鍵 X2"}.get(
                shortcut["key"], shortcut["key"],
            )
            instructions = (f"按住 {label} 說話，放開後輸入文字。" if shortcut["hold_mode"]
                            else f"按一下 {label} 開始說話，再按一次輸入文字。")
        self.practice_summary.set(f"伺服器 {host or '未設定'}，連接埠 {port or '未設定'}\n麥克風 {microphone}\n{instructions}")

    def invalidate_practice(self, *_args):
        if self.practice_cancel is not None:
            self.stop_practice()
        elif self.practice_text.get("1.0", "end-1c"):
            self.practice_status.set("辨識設定已變更。可再次試講以測試目前的設定。")
        self.update_practice_summary()

    def start_practice(self, *, microphone_only=False):
        if self.practice_cancel is not None:
            return
        mic = self.variables["input_device"].get()
        fields = {"input_device": self.device_choices.get(mic, mic.strip() or None)}
        if not microphone_only:
            fields.update({key: self.variables[key].get() for key in ("addr", "port", "language", "context")})
        try:
            values = validate(fields)
        except SettingsError as exc:
            field, message = next(iter(exc.errors.items()))
            self.practice_status.set(message)
            widget = self.widgets[field]
            self.notebook.select(widget.master)
            self.errors[field][0].set("錯誤：" + message)
            widget.focus_set()
            return

        cancelled = self.practice_cancel = threading.Event()
        self.practice_peak = 0.0
        replay = microphone_only and self.replay_microphone.get()
        self.practice_button.configure(state="disabled")
        self.microphone_button.configure(state="disabled")
        self.replay_check.state(["disabled"])
        self.practice_stop.configure(state="normal")
        self.practice_status.set(f"正在開啟麥克風，請說一句話。將錄製 {SAMPLE_SECONDS} 秒。")

        def report_level(peak):
            self.practice_peak = peak

        def worker():
            started = time.time()
            try:
                sample = microphone_sample(values["input_device"], cancelled, report_level)
            except DiagnosticError as exc:
                result = ("failure", str(exc))
            except Exception:
                result = ("failure", "無法錄音。請檢查麥克風權限、裝置連線及是否被其他程式獨占。")
            else:
                result = ("cancelled", "")
                if sample and replay and not cancelled.is_set():
                    self.pending.put(("practice", (cancelled, "replaying", "")))
                    try:
                        replay_sample(sample, cancelled)
                        result = ("replayed", "")
                    except DiagnosticError as exc:
                        result = ("failure", str(exc))
                    except Exception:
                        result = ("failure", "已收到麥克風聲音，回放失敗。請檢查系統預設喇叭或耳機，再按「只測麥克風」。")
                elif sample and microphone_only:
                    result = ("microphone", "")
                elif sample and not cancelled.is_set():
                    self.pending.put(("practice", (cancelled, "recognizing", "")))
                    try:
                        text = asyncio.run(transcribe_sample(values, sample, started, cancelled))
                        result = ("success", text)
                    except DiagnosticError as exc:
                        result = ("failure", str(exc))
                    except Exception:
                        result = ("failure", "辨識連線中斷。請在「連線」頁測試伺服器，並確認模型已就緒。")
            self.pending.put(("practice", (cancelled, *result)))

        threading.Thread(target=worker, daemon=True, name="settings-practice").start()

    def stop_practice(self):
        if self.practice_cancel is not None:
            self.practice_cancel.set()
            self.practice_status.set("正在停止試講……")
            self.practice_stop.configure(state="disabled")

    def handle_practice_event(self, cancelled, stage, value):
        if cancelled is not self.practice_cancel:
            return
        if stage in ("recognizing", "replaying"):
            if not cancelled.is_set():
                self.practice_status.set("錄音完成，正在等候伺服器辨識。" if stage == "recognizing"
                                         else "正在用系統預設喇叭回放剛才的錄音。")
            return
        self.practice_cancel = None
        self.practice_peak = 0.0
        self.practice_button.configure(state="normal")
        self.microphone_button.configure(state="normal")
        self.replay_check.state(["!disabled"])
        self.practice_stop.configure(state="disabled")
        if cancelled.is_set() or stage == "cancelled":
            self.practice_status.set("已停止試講。")
        elif stage == "failure":
            self.practice_status.set(value)
        elif stage == "microphone":
            self.practice_status.set("麥克風測試成功。錄音在這台電腦完成，已釋放測試音訊。")
        elif stage == "replayed":
            self.practice_status.set("本機回放完成。若聲音來自其他麥克風，請到「錄音與快捷鍵」重新選擇。")
        else:
            self.practice_text.delete("1.0", "end")
            self.practice_text.insert("1.0", value)
            self.practice_status.set("試講成功。可檢查文字，或儲存設定後用快捷鍵聽寫。")

    def mark_dirty(self, key):
        self.touched.add(key)
        self.status.set("有尚未儲存的變更；儲存後請重新啟動 Client。")

    def field(self, page, row, key, label, help_text="", choices=None, boolean=False, editable=False):
        ttk.Label(page, text=label).grid(row=row, column=0, sticky="w", padx=(0, 16), pady=(6, 0))
        value = self.effective[key]
        if key == "input_device":
            label = device_label(value)
            self.device_choices[label] = value
            value = label
        variable = tk.BooleanVar(value=value) if boolean else tk.StringVar(value="" if value is None else str(value))
        self.variables[key] = variable
        if boolean:
            widget = ttk.Checkbutton(page, variable=variable)
        elif choices is not None:
            widget = ttk.Combobox(page, textvariable=variable, values=choices, state="normal" if editable else "readonly")
        else:
            widget = ttk.Entry(page, textvariable=variable)
        widget.grid(row=row, column=1, sticky="ew", pady=(6, 0))
        self.widgets[key] = widget
        error = tk.StringVar(value=help_text)
        self.errors[key] = (error, help_text)
        ttk.Label(page, textvariable=error, wraplength=600).grid(row=row + 1, column=0, columnspan=2, sticky="w", pady=(2, 8))
        variable.trace_add("write", lambda *_: self.mark_dirty(key))
        widget.bind("<FocusOut>", lambda _event: self.validate_form(focus=False))
        return widget

    def connection_page(self):
        page = self.pages["連線"]
        self.field(page, 0, "addr", "Server 主機", "Server 的主機名稱或 IP；Server 在同一台電腦時填 127.0.0.1。")
        self.field(page, 2, "port", "WebSocket 連接埠", "預設 6016。HTTP／Web 轉錄服務使用不同連接埠。")
        self.test_button = ttk.Button(page, text="測試 Server 連線", command=self.test_connection)
        self.test_button.grid(row=4, column=0, columnspan=2, sticky="w", pady=12)
        self.connection_status = tk.StringVar(value="會測試 WebSocket 握手；不會錄音或上傳內容。")
        ttk.Label(page, textvariable=self.connection_status, wraplength=650).grid(row=5, column=0, columnspan=2, sticky="w")
        self.field(page, 6, "language", "辨識語言", "auto 自動偵測；支援的語言依 Server 模型而定。")
        self.field(page, 8, "mic_live_preview", "即時聽寫預覽",
                   "錄音時在「最近逐字稿」顯示目前辨識結果。語音會分成較短的片段辨識，結果可能受斷句影響。", boolean=True)
        self.editor_field(page, "context", "辨識提示詞", row=10, height=4)

    def recording_page(self):
        page = self.pages["錄音與快捷鍵"]
        self.mic = self.field(page, 0, "input_device", "麥克風", "留空使用系統預設。同名同介面以裝置編號區分；編號可能變動，增減裝置後請重新選擇。", choices=("",), editable=True)
        ttk.Button(page, text="重新整理麥克風", command=self.refresh_devices).grid(row=2, column=0, sticky="w")
        self.device_names = tk.StringVar(value="尚未讀取裝置。")
        ttk.Label(page, textvariable=self.device_names, wraplength=480).grid(row=2, column=1, sticky="w")
        self.field(page, 3, "threshold", "長按觸發時間（秒）", "預設 0.3 秒；短按仍保留按鍵原本功能。")
        self.field(page, 5, "save_audio", "保留錄音檔", boolean=True)
        ttk.Label(page, text="快捷鍵（選取後編輯，再按「套用按鍵」）").grid(row=7, column=0, columnspan=2, sticky="w")
        self.shortcut_list = ttk.Treeview(page, columns=("key", "type", "mode", "enabled"), show="headings", height=3, selectmode="browse")
        for key, title in (("key", "按鍵"), ("type", "類型"), ("mode", "模式"), ("enabled", "啟用")):
            self.shortcut_list.heading(key, text=title)
            self.shortcut_list.column(key, width=130, stretch=True)
        self.shortcut_list.grid(row=8, column=0, columnspan=2, sticky="ew", pady=6)
        self.shortcut_list.bind("<<TreeviewSelect>>", self.select_shortcut)
        edit = ttk.Frame(page)
        edit.grid(row=9, column=0, columnspan=2, sticky="ew")
        self.key = tk.StringVar(value="caps_lock")
        self.kind = tk.StringVar(value="keyboard")
        self.hold = tk.BooleanVar(value=True)
        self.suppress = tk.BooleanVar(value=True)
        self.enabled = tk.BooleanVar(value=True)
        for variable in (self.key, self.kind, self.hold, self.suppress, self.enabled):
            variable.trace_add("write", self.mark_shortcut_draft)
        ttk.Label(edit, text="按鍵").grid(row=0, column=0, sticky="w")
        ttk.Entry(edit, textvariable=self.key, width=24).grid(row=0, column=1, padx=6)
        ttk.Label(edit, text="類型").grid(row=0, column=2, sticky="w")
        ttk.Combobox(edit, textvariable=self.kind, values=("keyboard", "mouse"), state="readonly", width=12).grid(row=0, column=3, padx=6)
        ttk.Button(edit, text="錄製按鍵", command=self.record_shortcut).grid(row=2, column=3, sticky="w", padx=6)
        for column, (label, variable) in enumerate((("按住錄音", self.hold), ("阻擋原按鍵", self.suppress), ("啟用", self.enabled))):
            ttk.Checkbutton(edit, text=label, variable=variable).grid(row=1, column=column, sticky="w", pady=6)
        for column, (label, command) in enumerate((("套用按鍵", self.update_shortcut), ("新增", lambda: self.update_shortcut(new=True)), ("移除", self.remove_shortcut))):
            ttk.Button(edit, text=label, command=command).grid(row=2, column=column, sticky="w", pady=4)
        error = tk.StringVar(value="例如 `+1、f1+f2+f3、f13；滑鼠 x1／x2。組合鍵不阻擋原按鍵；切換模式再按一次停止。")
        self.errors["shortcuts"] = (error, error.get())
        ttk.Label(page, textvariable=error, wraplength=660).grid(row=10, column=0, columnspan=2, sticky="w", pady=4)
        self.render_shortcuts()

    def mark_shortcut_draft(self, *_args):
        self.shortcut_draft_dirty = True

    def record_shortcut(self):
        if self.capture_dialog is not None:
            self.capture_dialog.focus_set()
            return
        dialog = tk.Toplevel(self.root)
        self.capture_dialog = dialog
        capture = ShortcutCapture()
        pending_releases = {}
        dialog.title("錄製快捷鍵")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        frame = ttk.Frame(dialog, padding=20)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="同時按住所需按鍵，再全部放開。Esc 取消。", wraplength=440).pack(anchor="w")
        ttk.Label(frame, text="錄製前請先結束執行中的 Client，避免觸發既有錄音快捷鍵。", wraplength=440).pack(anchor="w", pady=(8, 0))
        preview = tk.StringVar(value="等待按鍵……")
        ttk.Label(frame, textvariable=preview, wraplength=440, padding=(0, 16)).pack(anchor="w")

        def close():
            for _event, after_id in pending_releases.values():
                dialog.after_cancel(after_id)
            pending_releases.clear()
            dialog.grab_release()
            dialog.destroy()
            self.capture_dialog = None
            self.cancel_capture = None

        self.cancel_capture = close

        def press(event):
            if event.keysym == "Escape":
                close()
                return "break"
            pending = pending_releases.get(event.keycode)
            if pending is not None and pending[0].time == event.time:
                # X11 autorepeat sends a release/press pair with the same
                # keycode and timestamp while the physical key stays held.
                dialog.after_cancel(pending[1])
                del pending_releases[event.keycode]
            # A different key press must not join a key already released.
            for keycode in list(pending_releases):
                flush_release(keycode)
                if self.capture_dialog is None:
                    return "break"
            try:
                preview.set(capture.press(event))
            except ValueError as exc:
                capture.held.clear()
                capture.chord = None
                preview.set(str(exc))
            return "break"

        def flush_release(keycode):
            event, after_id = pending_releases.pop(keycode)
            dialog.after_cancel(after_id)
            result = capture.release(event)
            if result:
                self.kind.set("keyboard")
                self.key.set(result)
                self.status.set("已錄製；請按「套用按鍵」或「新增」，再儲存設定。")
                close()

        def release(event):
            previous = pending_releases.pop(event.keycode, None)
            if previous is not None:
                dialog.after_cancel(previous[1])
            # Allow the matching repeat press to reach Tk before accepting a
            # release. This delay only affects the settings recorder, not audio.
            after_id = dialog.after(15, lambda: flush_release(event.keycode))
            pending_releases[event.keycode] = (event, after_id)
            return "break"

        def focus_lost(_event):
            # Losing focus may also lose releases. Discard partial input, rather
            # than leaving a modifier stuck in the next captured combination.
            for _event, after_id in pending_releases.values():
                dialog.after_cancel(after_id)
            pending_releases.clear()
            capture.held.clear()
            capture.chord = None
            preview.set("焦點已移開；請回到此視窗重新按下完整組合。")

        ttk.Button(frame, text="取消", command=close, takefocus=False).pack(anchor="e")
        dialog.bind("<KeyPress>", press)
        dialog.bind("<KeyRelease>", release)
        dialog.bind("<FocusOut>", focus_lost)
        dialog.protocol("WM_DELETE_WINDOW", close)
        dialog.grab_set()
        dialog.focus_set()

    def render_shortcuts(self, selected=0):
        self.shortcut_list.delete(*self.shortcut_list.get_children())
        for i, item in enumerate(self.shortcuts):
            self.shortcut_list.insert("", "end", iid=str(i), values=(item["key"], item["type"], "按住" if item["hold_mode"] else "切換", "是" if item["enabled"] else "否"))
        if self.shortcuts:
            self.shortcut_list.selection_set(str(min(selected, len(self.shortcuts) - 1)))
            self.select_shortcut()

    def select_shortcut(self, _event=None):
        selected = self.shortcut_list.selection()
        if selected:
            item = self.shortcuts[int(selected[0])]
            for variable, key in ((self.key, "key"), (self.kind, "type"), (self.hold, "hold_mode"), (self.suppress, "suppress"), (self.enabled, "enabled")):
                variable.set(item[key])
            self.shortcut_draft_dirty = False
        self.update_practice_summary()

    def update_shortcut(self, new=False):
        item = {"key": self.key.get().strip().lower(), "type": self.kind.get(), "hold_mode": self.hold.get(), "suppress": self.suppress.get(), "enabled": self.enabled.get()}
        proposed = copy.deepcopy(self.shortcuts)
        selected = self.shortcut_list.selection()
        if selected and not new:
            proposed[int(selected[0])] = item
        else:
            proposed.append(item)
        try:
            proposed = validate({"shortcuts": proposed})["shortcuts"]
        except SettingsError as exc:
            self.errors["shortcuts"][0].set(exc.errors["shortcuts"])
            return
        self.shortcuts = proposed
        self.mark_dirty("shortcuts")
        self.render_shortcuts(int(selected[0]) if selected and not new else len(proposed) - 1)
        self.errors["shortcuts"][0].set(self.errors["shortcuts"][1])

    def remove_shortcut(self):
        selected = self.shortcut_list.selection()
        if selected:
            proposed = copy.deepcopy(self.shortcuts)
            del proposed[int(selected[0])]
            try:
                validate({"shortcuts": proposed})
            except SettingsError as exc:
                self.errors["shortcuts"][0].set(exc.errors["shortcuts"])
                return
            self.shortcuts = proposed
            self.render_shortcuts()
            self.mark_dirty("shortcuts")

    def output_page(self):
        page = self.pages["輸出"]
        self.field(page, 0, "paste", "使用剪貼簿貼上", "關閉時逐字輸入；開啟時以 Ctrl+V 貼上。", boolean=True)
        self.field(page, 2, "restore_clip", "貼上後還原剪貼簿", boolean=True)
        self.field(page, 4, "traditional_convert", "轉為繁體中文", boolean=True)
        self.field(page, 6, "traditional_locale", "繁體地區", "zh-tw：臺灣；zh-hant：一般繁體；zh-hk：香港。", choices=("zh-tw", "zh-hant", "zh-hk"))
        self.field(page, 8, "trash_punc_thresh", "短句去尾端標點門檻", "單詞數低於此值時，移除進階設定指定的尾端標點。0 停用。")
        self.field(page, 10, "llm_enabled", "啟用 LLM 潤色", "在設定檔頁管理角色。", boolean=True)
        self.editor_field(page, "hotwords", "熱詞（每行一詞）", row=12)
        self.editor_field(page, "replacement_rules", "替換規則", row=14)

    def system_page(self):
        page = self.pages["啟動與系統"]
        try:
            status = self.autostart.status()
            description = status.describe()
        except OSError as exc:
            # 登錄檔讀取失敗不應讓整個設定視窗打不開；停用此選項，未勾動就不會寫入。
            status = None
            description = f"無法讀取開機自動啟動狀態：{exc}"
        self.autostart_var = tk.BooleanVar(value=status is not None and status.enabled)
        self.autostart_check = ttk.Checkbutton(page, text="登入 Windows 時自動啟動 Client（背景執行並常駐系統匣）", variable=self.autostart_var)
        self.autostart_check.grid(row=0, column=0, columnspan=2, sticky="w")
        if status is None or status.state == UNSUPPORTED:
            self.autostart_check.state(["disabled"])
        self.autostart_status = tk.StringVar(value=description)
        ttk.Label(page, textvariable=self.autostart_status, wraplength=650).grid(row=1, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Label(page, text="使用目前使用者的「啟動應用程式」，不需系統管理員權限，也可在工作管理員停用。儲存時立即生效，不需重新啟動 Client。", wraplength=650).grid(row=2, column=0, columnspan=2, sticky="w", pady=(0, 16))
        self.autostart_var.trace_add("write", self.mark_autostart_dirty)
        folders = ttk.Frame(page)
        folders.grid(row=3, column=0, columnspan=2, sticky="w")
        for column, (label, path) in enumerate((("開啟日誌資料夾", log_directory()), ("開啟設定資料夾", self.path.parent), ("開啟 user 資料夾", user_dir()), ("開啟程式資料夾", program_directory()))):
            ttk.Button(folders, text=label, command=lambda path=path: self.open_folder(path)).grid(row=0, column=column, sticky="w", padx=(0, 8))
        ttk.Label(page, text="排查問題請先看 client_latest.log。", wraplength=550).grid(row=4, column=0, columnspan=2, sticky="w", pady=(8, 0))

    def mark_autostart_dirty(self, *_args):
        self.autostart_dirty = True
        self.status.set("有尚未儲存的變更；開機自動啟動會在儲存時立即更新。")

    def apply_autostart(self) -> bool:
        try:
            status = self.autostart.set_enabled(self.autostart_var.get())
        except OSError as exc:
            messagebox.showerror("無法更新開機自動啟動", str(exc), parent=self.root)
            return False
        self.autostart_var.set(status.enabled)
        self.autostart_status.set(status.describe())
        self.autostart_dirty = False
        return True

    def open_folder(self, path: Path):
        try:
            path.mkdir(parents=True, exist_ok=True)
            if sys.platform == "win32":
                os.startfile(path)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])
        except OSError as exc:
            messagebox.showerror("無法開啟資料夾", f"{path}\n{exc}", parent=self.root)

    def sources_page(self):
        page = self.pages["設定來源"]
        self.heading(page, "設定檔")
        ttk.Label(page, text=str(self.path), wraplength=530).grid(row=1, column=0, columnspan=2, sticky="w")
        actions = ttk.Frame(page)
        actions.grid(row=2, column=0, columnspan=2, sticky="w", pady=(10, 14))
        for label, command in (("匯出設定…", self.export_profile), ("匯入設定…", self.import_profile),
                               ("開啟位置", lambda: self.open_folder(self.path.parent))):
            ttk.Button(actions, text=label, command=command).pack(side="left", padx=(0, 6))
        self.editor_field(page, "roles", "LLM 角色（JSON）", row=3, height=8)
        self.editor_field(page, "advanced", "進階設定（JSON）", row=5, height=10)

    def editor_field(self, page, key, label, *, row, height=6):
        ttk.Label(page, text=label).grid(row=row, column=0, columnspan=2, sticky="w", pady=(8, 4))
        editor = ScrolledText(page, height=height, width=38, wrap="word")
        if self.styled:
            editor.configure(background=SURFACE, foreground=INK, font=(FONT, 10), relief="flat",
                             padx=8, pady=8, highlightbackground=BORDER, highlightthickness=1)
        editor.grid(row=row + 1, column=0, columnspan=2, sticky="ew")
        if key == "context":
            variable = tk.StringVar(value=self.effective["context"])
            self.variables[key] = variable
            self.widgets[key] = editor
            variable.trace_add("write", lambda *_: self.mark_dirty(key))
            variable.trace_add("write", lambda *_: self.sync_context(editor, variable))
        self.profile_texts[key] = editor
        editor.insert("1.0", self.editor_value(key))
        editor.edit_modified(False)

        def modified(_event):
            if editor.edit_modified():
                editor.edit_modified(False)
                if key == "context":
                    self.variables[key].set(editor.get("1.0", "end-1c"))
                else:
                    self.mark_dirty(key)

        editor.bind("<<Modified>>", modified)

    @staticmethod
    def sync_context(editor, variable):
        if editor.get("1.0", "end-1c") != variable.get():
            editor.delete("1.0", "end")
            editor.insert("1.0", variable.get())
            editor.edit_modified(False)

    def editor_value(self, key):
        if key == "advanced":
            keys = DEFAULTS.keys() - self.variables.keys() - {"shortcuts"}
            return json.dumps({name: self.effective[name] for name in sorted(keys)}, ensure_ascii=False, indent=2)
        value = self.effective[key]
        return json.dumps(value, ensure_ascii=False, indent=2) if key == "roles" else value

    def export_profile(self):
        if self.read_error:
            self.status.set("請先匯入可讀取的設定，或還原預設。")
            return
        if (self.touched or self.imported_fields) and not messagebox.askyesno("匯出已儲存的設定", "匯出上次儲存的內容，繼續嗎？", parent=self.root):
            return
        include_secrets = messagebox.askyesno("包含 LLM 金鑰？", "完整備份可包含角色金鑰。分享設定時請選「否」。", default="no", parent=self.root)
        include_mic = messagebox.askyesno("包含麥克風？", "其他電腦可能沒有這個裝置。", default="no", parent=self.root)
        target = filedialog.asksaveasfilename(parent=self.root, defaultextension=".json",
                                              initialfile=time.strftime("CapsWriter-%Y%m%d.json"),
                                              filetypes=[("CapsWriter JSON", "*.json")])
        if not target:
            return
        try:
            values = initialize_profile(self.path, persist=False)
        except (SettingsError, OSError) as exc:
            messagebox.showerror("匯出失敗", str(exc), parent=self.root)
            return
        if not include_secrets:
            for role in values.get("roles", {}).values():
                role.pop("api_key", None)
        if not include_mic:
            values.pop("input_device", None)
        try:
            if Path(target).resolve() == self.path.resolve():
                raise SettingsError({"settings": "請選擇不同於使用中設定檔的路徑"})
            save_overrides(values, Path(target))
        except (SettingsError, OSError) as exc:
            messagebox.showerror("匯出失敗", str(exc), parent=self.root)
            return
        self.status.set(f"已匯出 {target}")

    def import_profile(self):
        source = filedialog.askopenfilename(parent=self.root, filetypes=[("CapsWriter JSON", "*.json")])
        if not source:
            return
        try:
            _, values = read_import(Path(source))
        except SettingsError as exc:
            messagebox.showerror("匯入失敗", str(exc), parent=self.root)
            return
        draft = self.validate_form(focus=False)
        if draft is None:
            self.status.set("目前表單含有無效的變更。請修正後再匯入。")
            return
        changed = sorted(key for key, value in values.items() if {**self.effective, **draft}.get(key) != value)
        body = f"將變更 {len(changed)} 個欄位\n{', '.join(changed)}\n\n套用到表單後，可先試講再儲存。"
        if not messagebox.askyesno("匯入設定", body, parent=self.root):
            return
        self.import_draft = {**draft, **values}
        self.reload_fields(self.import_draft)
        self.imported_fields = set(self.import_draft)
        self.touched.clear()
        self.status.set(f"已載入 {Path(source).name}，請儲存以套用。")

    def collect(self):
        values = self.import_draft.copy()
        errors = {}
        for key in self.touched:
            if key == "shortcuts":
                values[key] = copy.deepcopy(self.shortcuts)
                continue
            if key in self.profile_texts and key != "context":
                contents = self.profile_texts[key].get("1.0", "end-1c")
                if key in ("roles", "advanced"):
                    try:
                        value = json.loads(contents)
                        if not isinstance(value, dict):
                            raise ValueError
                        if key == "advanced" and set(value) - (DEFAULTS.keys() - self.variables.keys() - {"shortcuts"}):
                            raise ValueError
                    except ValueError:
                        errors[key] = "請輸入有效的設定 JSON 物件"
                        continue
                    if key == "advanced":
                        values.update(value)
                    else:
                        values[key] = value
                else:
                    values[key] = contents
                continue
            value = self.variables[key].get()
            if key in ("threshold", "trash_punc_thresh"):
                try:
                    value = float(value) if key == "threshold" else int(value)
                except ValueError:
                    errors[key] = "請輸入有效數字" if key == "threshold" else "請輸入整數"
                    continue
            if key == "input_device":
                value = self.device_choices.get(value, value.strip() or None)
            values[key] = value
        if errors:
            raise SettingsError(errors)
        return validate(values)

    def validate_form(self, focus=True):
        for variable, help_text in self.errors.values():
            variable.set(help_text)
        try:
            return self.collect()
        except SettingsError as exc:
            for key, message in exc.errors.items():
                if key in self.errors:
                    self.errors[key][0].set("錯誤：" + message)
            if focus:
                self.status.set(str(exc))
                key = next(iter(exc.errors))
                if key in self.widgets:
                    widget = self.widgets[key]
                    self.notebook.select(widget.master)
                    widget.focus_set()
                elif key in self.profile_texts:
                    widget = self.profile_texts[key]
                    self.notebook.select(widget.master)
                    widget.focus_set()
            return None

    def save(self) -> bool:
        if self.read_error and not self.imported_fields:
            # 開機自動啟動存於登錄檔，與無法讀取的 JSON 無關，仍可單獨套用。
            if self.autostart_dirty:
                self.apply_autostart()
            self.status.set("請匯入可讀取的設定，或還原預設。")
            return False
        if self.shortcut_draft_dirty:
            self.notebook.select(self.pages["錄音與快捷鍵"])
            self.status.set("快捷鍵編輯尚未套用；請先按「套用按鍵」或「新增」，再儲存設定。")
            return False
        values = self.validate_form()
        if values is None:
            return False
        try:
            if self.read_error:
                self.overrides = effective_settings(self.config, values)
                save_overrides(self.overrides, self.path)
                self.read_error = None
            else:
                self.overrides = save_profile_changes(values, self.path)
        except (OSError, SettingsError) as exc:
            messagebox.showerror("儲存失敗", str(exc), parent=self.root)
            return False
        self.reload_fields()
        self.touched.clear()
        self.imported_fields.clear()
        self.import_draft.clear()
        if self.autostart_dirty and not self.apply_autostart():
            self.status.set("設定檔已儲存，Windows 自動啟動設定仍待套用。")
            return False
        self.saved = True
        if self.from_client:
            self.status.set("已儲存。按「儲存並重新啟動 Client」立即套用，或稍後從系統匣選擇「重启」。")
        else:
            self.status.set("已儲存。Client 執行中時請從系統匣選擇「重启」套用；執行中的錄音不會被中途變更。")
        return True

    def save_and_restart(self):
        if self.save():
            self.restart_requested = True
            self.close()

    def save_and_close(self):
        if self.save():
            self.close()

    def reset(self):
        if not messagebox.askyesno("還原預設", "將設定、熱詞與角色還原為出廠預設？", parent=self.root):
            return
        try:
            self.overrides = reset_profile(self.path)
        except (OSError, SettingsError) as exc:
            messagebox.showerror("儲存失敗", str(exc), parent=self.root)
            return
        self.read_error = None
        self.reload_fields()
        self.touched.clear()
        self.imported_fields.clear()
        self.import_draft.clear()
        self.saved = True
        self.status.set("已還原預設。請重新啟動 Client。")

    def reload_fields(self, draft=None):
        self.effective = effective_settings(self.config, {**self.overrides, **(draft or {})})
        for key, variable in self.variables.items():
            value = self.effective[key]
            if key == "input_device":
                label = device_label(value)
                self.device_choices[label] = value
                value = label
            value = "" if value is None else value
            if key in ("threshold", "trash_punc_thresh"):
                value = str(value)
            if variable.get() != value:
                variable.set(value)
        self.shortcuts = copy.deepcopy(self.effective["shortcuts"])
        self.render_shortcuts()
        for key, editor in self.profile_texts.items():
            editor.delete("1.0", "end")
            editor.insert("1.0", self.editor_value(key))
            editor.edit_modified(False)

    def invalidate_connection(self, *_args):
        self.connection_probe = None
        self.test_button.state(["!disabled"])
        self.connection_status.set("連線設定已變更，請重新測試目前的主機與連接埠。")
        self.link_state.set("○ 位址已變更")

    def test_connection(self):
        try:
            values = validate({key: self.variables[key].get() for key in ("addr", "port")})
        except SettingsError as exc:
            for key, message in exc.errors.items():
                self.errors[key][0].set("錯誤：" + message)
            self.notebook.select(self.pages["連線"])
            return
        probe = self.connection_probe = object()
        endpoint = websocket_url(values["addr"], values["port"])
        self.test_button.configure(state="disabled")
        self.connection_status.set(f"正在測試 {endpoint}，最多約 6 秒……")
        self.link_state.set("↻ 測試連線中")

        def worker():
            try:
                asyncio.run(probe_connection(values["addr"], values["port"]))
                result = f"連線成功，{endpoint} 已接受握手。可到「試講與檢查」測試麥克風與辨識。"
            except Exception as exc:
                result = f"無法連線到 {endpoint}。請確認 Server 已啟動、主機／連接埠與防火牆。\n{type(exc).__name__}: {exc}"
            self.pending.put(("connection", (probe, result, result.startswith("連線成功"))))

        threading.Thread(target=worker, daemon=True, name="settings-connection-test").start()

    def refresh_devices(self):
        self.device_names.set("正在讀取麥克風……")

        def worker():
            try:
                import sounddevice
                choices = input_device_choices(sounddevice)
                result = (choices, f"找到 {len(choices)} 個麥克風，可從上方清單選擇。" if choices else "未找到麥克風；請檢查 Windows 麥克風權限及裝置連線。")
            except Exception as exc:
                result = ([], f"無法列出裝置：{exc}。仍可輸入裝置名稱或留空使用預設。")
            self.pending.put(("devices", result))

        threading.Thread(target=worker, daemon=True, name="settings-audio-devices").start()

    def poll(self):
        if self.poll_after_id is not None:
            self.root.after_cancel(self.poll_after_id)
            self.poll_after_id = None
        if self.closed:
            return
        try:
            while True:
                kind, result = self.pending.get_nowait()
                if kind == "connection":
                    probe, message, connected = result
                    if probe is self.connection_probe:
                        self.connection_status.set(message)
                        self.link_state.set("● WebSocket 已連線" if connected else "○ 無法連線")
                        self.test_button.configure(state="normal")
                elif kind == "devices":
                    choices, message = result
                    self.device_choices.update({item["label"]: item["value"] for item in choices})
                    self.mic.configure(values=("", *(item["label"] for item in choices)))
                    self.device_names.set(message)
                elif kind == "practice":
                    self.handle_practice_event(*result)
        except queue.Empty:
            pass
        self.practice_level.set(min(self.practice_peak ** 0.5 * 100, 100))
        self.volume_text.set(f"麥克風音量 {self.practice_level.get():.0f}%")
        self.poll_after_id = self.root.after(100, self.poll)

    def close(self):
        if (self.touched or self.imported_fields or self.shortcut_draft_dirty or self.autostart_dirty) and not messagebox.askyesno("尚未儲存", "捨棄尚未儲存的變更並關閉？", parent=self.root):
            return
        if self.cancel_capture is not None:
            self.cancel_capture()
        self.cancel_pending_work()
        self.root.destroy()

    def cancel_pending_work(self, event=None):
        if event is not None and event.widget is not self.root:
            return
        self.closed = True
        if self.practice_cancel is not None:
            self.practice_cancel.set()
        if self.poll_after_id is not None:
            self.root.after_cancel(self.poll_after_id)
            self.poll_after_id = None


def program_directory() -> Path:
    import config_client

    return Path(config_client.BASE_DIR)


def log_directory() -> Path:
    # 與 core.logger 相同：可用 CAPSWRITER_LOG_DIR 覆寫。
    return Path(os.environ.get("CAPSWRITER_LOG_DIR") or program_directory() / "logs")


def open_settings(from_client: bool = False, *, first_run: bool = False, section: str | None = None) -> SettingsWindow:
    from config_client import ClientConfig

    root = tk.Tk()
    window = SettingsWindow(root, ClientConfig, from_client=from_client, first_run=first_run, section=section)
    root.mainloop()
    return window


def run_settings(*, first_run: bool = False) -> bool:
    return open_settings(first_run=first_run).saved
