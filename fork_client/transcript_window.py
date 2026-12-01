"""Recovery panel hosted on the desktop client's existing Tk event loop."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

from .transcripts import TranscriptHistory


class TranscriptPanel:
    def __init__(self, window, history: TranscriptHistory, copy):
        self.window = window
        self.history = history
        self.copy = copy
        self.entries = None
        self.selected = None
        window.title("CapsWriter · 最近逐字稿")
        frame = ttk.Frame(window, padding=12)
        frame.pack(fill="both", expand=True)
        self.picker = ttk.Combobox(frame, state="readonly", width=55)
        self.picker.pack(fill="x")
        self.picker.bind("<<ComboboxSelected>>", lambda _: self.show_selected())
        self.status = ttk.Label(frame)
        self.status.pack(anchor="w", pady=6)
        ttk.Label(frame, text="辨識原文").pack(anchor="w")
        self.original = ScrolledText(frame, height=4, width=55, wrap="word")
        self.original.pack(fill="both", expand=True)
        ttk.Label(frame, text="可編輯的複製內容").pack(anchor="w", pady=(8, 0))
        self.editor = ScrolledText(frame, height=6, width=55, wrap="word")
        self.editor.pack(fill="both", expand=True)
        actions = ttk.Frame(frame)
        actions.pack(fill="x", pady=(10, 0))
        self.copy_button = ttk.Button(actions, text="複製內容", command=self.copy_result)
        self.copy_button.pack(side="left")
        self.notice = ttk.Label(actions)
        self.notice.pack(side="left", padx=6)
        self.clear_button = ttk.Button(actions, text="清空清單", command=self.clear)
        self.clear_button.pack(side="right")
        self._timer = None
        self._tick()
        window.bind("<Destroy>", self._on_destroy, add="+")

    def _tick(self):
        self.refresh()
        self._timer = self.window.after(300, self._tick)

    def _on_destroy(self, event):
        if event.widget is self.window and self._timer is not None:
            self.window.after_cancel(self._timer)

    def refresh(self):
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
        self.picker.configure(values=[
            f"{entry.number} · {entry.received:%H:%M:%S}  {' '.join(entry.original[:60].split())}"
            for entry in entries
        ])
        if entries:
            index = next((i for i, entry in enumerate(entries) if entry.number == selected_number), 0)
            self.picker.current(index)
        else:
            self.picker.set("")
        self.show_selected()

    def show_selected(self):
        index = self.picker.current()
        entry = self.entries[index] if index >= 0 else None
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
