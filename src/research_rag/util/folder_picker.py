"""Native OS folder picker with a graceful fallback."""

from __future__ import annotations

from pathlib import Path


def pick_folder(title: str = "Select a folder", initial_dir: str | Path | None = None) -> str | None:
    """Open a native directory chooser and return the chosen path.

    Returns ``None`` when the user cancels or when no GUI backend is
    available (e.g. headless Linux), letting callers fall back to manual input.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None

    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        start = str(initial_dir) if initial_dir else str(Path.home())
        path = filedialog.askdirectory(initialdir=start, title=title, mustexist=True)
        root.destroy()
        return path if path else None
    except Exception:
        return None
