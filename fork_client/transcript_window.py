"""Recovery panel hosted on the desktop client's existing Tk event loop."""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from .transcripts import TranscriptHistory
from .theme import BORDER, INK, SURFACE, FONT, configure


class TranscriptPanel:
    def __init__(self, window, history: TranscriptHistory, copy):
        self.window = window
        self.history = history
        self.copy = copy
        self.entries = None
        self.selected = None
        window.title("CapsWriter · 最近逐字稿")
        window.geometry("700x500")
        window.minsize(525, 400)
        styled = configure(window)
        frame = ttk.Frame(window, padding=16)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="最近逐字稿", style="CW.Heading.TLabel").pack(anchor="w", pady=(0, 12))
        self.live_preview = ttk.Label(frame, style="CW.Muted.TLabel", wraplength=470)
        body = ttk.PanedWindow(frame, orient="horizontal")
        self.body = body
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body, padding=(0, 0, 10, 0))
        detail = ttk.Frame(body, padding=(10, 0, 0, 0))
        body.add(left, weight=1)
        body.add(detail, weight=3)
        self.picker = ttk.Treeview(left, show="tree", selectmode="browse", height=10)
        self.picker.column("#0", width=180, minwidth=110)
        self.picker.pack(fill="both", expand=True)
        self.picker.bind("<<TreeviewSelect>>", lambda _: self.show_selected())
        self.status = ttk.Label(detail, style="CW.Muted.TLabel")
        self.status.pack(anchor="w", pady=6)
        ttk.Label(detail, text="辨識原文").pack(anchor="w")
        self.original = ScrolledText(detail, height=4, width=30, wrap="word")
        self.original.pack(fill="both", expand=True)
        ttk.Label(detail, text="可編輯的複製內容").pack(anchor="w", pady=(8, 0))
        self.editor = ScrolledText(detail, height=6, width=30, wrap="word")
        self.editor.pack(fill="both", expand=True)
        if styled:
            for widget in (self.original, self.editor):
                widget.configure(background=SURFACE, foreground=INK, font=(FONT, 10), relief="flat",
                                 padx=8, pady=8, highlightthickness=1, highlightbackground=BORDER)
        actions = ttk.Frame(detail)
        actions.pack(fill="x", pady=(10, 0))
        self.copy_button = ttk.Button(actions, text="複製內容", command=self.copy_result, style="CW.Primary.TButton")
        self.copy_button.pack(side="left")
        self.notice = ttk.Label(actions)
        self.notice.pack(side="left", padx=6)
        self.clear_button = ttk.Button(actions, text="清空清單", command=self.clear)
        self.clear_button.pack(side="right")
        self._timer = None
        self._tick()
        window.bind("<Control-Shift-C>", lambda _: self.copy_result() if self.selected else None)
        window.bind("<Destroy>", self._on_destroy, add="+")

    def _tick(self):
        self.refresh()
        self._timer = self.window.after(300, self._tick)

    def _on_destroy(self, event):
        if event.widget is self.window and self._timer is not None:
            self.window.after_cancel(self._timer)

    def refresh(self):
        preview = self.history.preview()
        if preview:
            self.live_preview.configure(text=f"聽寫預覽　{preview}")
            if not self.live_preview.winfo_manager():
                self.live_preview.pack(before=self.body, anchor="w", pady=(0, 8))
        elif self.live_preview.winfo_manager():
            self.live_preview.pack_forget()
        entries = self.history.snapshot()
        if entries == self.entries:
            return
        # Keep the draft being edited if ten newer results arrive. Selecting
        # another dictation releases it and restores the normal ten-item list.
        if (entries and self.selected and self.editor.edit_modified()
                and all(entry.number != self.selected.number for entry in entries)):
            entries = (*entries[:self.history.limit - 1], self.selected)
            if entries == self.entries:
                return
        selected_number = self.selected.number if self.selected else None
        self.entries = entries
        self.picker.delete(*self.picker.get_children())
        for entry in entries:
            self.picker.insert("", "end", iid=str(entry.number),
                               text=f"{entry.received:%H:%M:%S}  {' '.join(entry.original[:24].split())}")
        if entries:
            number = next((entry.number for entry in entries if entry.number == selected_number), entries[0].number)
            self.picker.selection_set(str(number))
        self.show_selected()

    def show_selected(self):
        selection = self.picker.selection()
        entry = next((entry for entry in self.entries if selection and str(entry.number) == selection[0]), None)
        same_entry = entry and self.selected and entry.number == self.selected.number
        self.status.configure(text=entry.status if entry else "本次執行還沒有逐字稿")
        if not same_entry:
            self.original.configure(state="normal")
            self.original.delete("1.0", "end")
            self.original.insert("1.0", entry.original if entry else "")
            self.original.configure(state="disabled")
            self.notice.configure(text="")
        if not same_entry or not self.editor.edit_modified():
            self.editor.configure(state="normal")
            self.editor.delete("1.0", "end")
            self.editor.insert("1.0", entry.result if entry else "")
            self.editor.edit_modified(False)
        self.selected = entry
        state = "normal" if entry else "disabled"
        self.editor.configure(state=state)
        self.copy_button.configure(state=state)
        self.clear_button.configure(state=state)

    def copy_result(self):
        copied = self.copy(self.editor.get("1.0", "end-1c"))
        self.notice.configure(text="已複製" if copied else "無法複製，請選取文字後手動複製")

    def clear(self):
        if messagebox.askyesno("清空清單", "清除本次執行的所有逐字稿？", parent=self.window):
            self.history.clear()
            self.refresh()


def show_transcripts(root, history: TranscriptHistory, copy):
    window = root.children.get("recent_transcripts")
    if window is None:
        window = tk.Toplevel(root, name="recent_transcripts")
        TranscriptPanel(window, history, copy)
    window.deiconify()
    window.lift()


def close_transcripts(root):
    window = root.children.get("recent_transcripts")
    if window is not None:
        window.destroy()
