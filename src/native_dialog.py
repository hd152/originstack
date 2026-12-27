"""Native Windows message boxes via ctypes -- no bundled GUI toolkit needed.

desktop_app.py previously used tkinter for its two dialogs (fatal-error
popup, close-confirmation), which pulls the entire Tcl/Tk runtime into a
packaged build for a couple of message boxes (~7-8MB of the exe's payload).
user32.dll's MessageBoxW is already on every Windows install and does the
same job in one call -- same "small ctypes wrapper over dependency weight"
choice src/notify.py already made for OS notifications.

On Windows these are native MessageBox calls. Elsewhere they use tkinter's own message boxes (imported on demand; the Qt window does not load Tk), and only fall back to a no-op if Tk cannot show one.
"""
from __future__ import annotations

import ctypes
import sys

MB_OK = 0x00000000
MB_ICONERROR = 0x00000010
MB_TOPMOST = 0x00040000


def _tk_box(title: str, message: str):
    """tkinter error box for non-Windows platforms. True, or None when Tk could not show it
    (no display, no Tk)."""
    try:
        from tkinter import messagebox
        messagebox.showerror(title, message)
        return True
    except Exception:
        return None


def show_error(title: str, message: str) -> bool:
    """Blocking native error dialog. Returns True if it was shown."""
    if sys.platform != "win32":
        return _tk_box(title, message) is not None
    try:
        ctypes.windll.user32.MessageBoxW(
            None, message, title, MB_OK | MB_ICONERROR | MB_TOPMOST)
        return True
    except Exception:
        return False
