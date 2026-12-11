"""Offline visual styles for the CapsWriter Windows control center."""
from __future__ import annotations

import ctypes
import sys
from tkinter import ttk

BACKGROUND = "#F7F8FA"
SURFACE = "#FFFFFF"
SIDEBAR = "#F0F2F5"
BORDER = "#DDE1E6"
INK = "#14171C"
MUTED = "#5B6470"
ACCENT = "#1F5FBF"
DANGER = "#B42318"
FONT = "Microsoft JhengHei UI" if sys.platform == "win32" else "TkDefaultFont"


def high_contrast() -> bool:
    if sys.platform != "win32":
        return False

    class HighContrast(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint), ("flags", ctypes.c_uint), ("scheme", ctypes.c_void_p)]

    setting = HighContrast(ctypes.sizeof(HighContrast))
    return bool(ctypes.windll.user32.SystemParametersInfoW(0x0042, setting.size, ctypes.byref(setting), 0)
                and setting.flags & 1)


def configure(root) -> bool:
    style = ttk.Style(root)
    style.configure("CW.Title.TLabel", font=(FONT, 18, "bold"))
    style.configure("CW.Heading.TLabel", font=(FONT, 14, "bold"))
    style.configure("CW.Nav.TButton", anchor="w", padding=(12, 9))
    style.configure("CW.Selected.TButton", anchor="w", padding=(12, 9))
    style.configure("CW.Primary.TButton", padding=(12, 7))
    if high_contrast():
        return False
    style.theme_use("clam")
    style.configure("TFrame", background=BACKGROUND)
    style.configure("TLabel", background=BACKGROUND, foreground=INK, font=(FONT, 10))
    style.configure("TButton", font=(FONT, 10), padding=(10, 6), bordercolor=BORDER, background=SURFACE)
    style.map("TButton", bordercolor=[("focus", ACCENT)], background=[("active", SIDEBAR)])
    style.configure("TEntry", padding=5, fieldbackground=SURFACE, bordercolor=BORDER)
    style.configure("TCombobox", padding=5, fieldbackground=SURFACE, bordercolor=BORDER)
    style.configure("TCheckbutton", background=BACKGROUND, font=(FONT, 10))
    style.configure("TLabelframe", background=BACKGROUND, bordercolor=BORDER)
    style.configure("TLabelframe.Label", background=BACKGROUND, foreground=INK, font=(FONT, 10, "bold"))
    style.configure("Treeview", rowheight=28, bordercolor=BORDER)
    style.map("Treeview", background=[("selected", ACCENT)], foreground=[("selected", SURFACE)])
    style.configure("CW.Title.TLabel", font=(FONT, 18, "bold"))
    style.configure("CW.Heading.TLabel", font=(FONT, 14, "bold"))
    style.configure("CW.Muted.TLabel", foreground=MUTED)
    style.configure("CW.Error.TLabel", foreground=DANGER)
    style.configure("CW.Nav.TFrame", background=SIDEBAR)
    style.configure("CW.Nav.TButton", anchor="w", padding=(12, 9), background=SIDEBAR, bordercolor=SIDEBAR)
    style.configure("CW.Selected.TButton", anchor="w", padding=(12, 9), background="#E2ECFD",
                    bordercolor=ACCENT, foreground="#154A99")
    style.configure("CW.Primary.TButton", padding=(12, 7), background=ACCENT, foreground=SURFACE, bordercolor=ACCENT)
    style.map("CW.Primary.TButton", background=[("active", "#184C9A")], foreground=[("disabled", "#DFE6F3")])
    style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=SIDEBAR)
    return True
