"""AdaptiveEye - Modern Minimal Tkinter Theme & Reusable Widgets.

Shared visual language across the Setup Wizard, Verification Gate,
Settings Control Center, and Developer Analytics Dashboard.
"""

import tkinter as tk
from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:
    from app.launcher.app_config import AppConfig

# Cohesive Minimal Dark Palette (GitHub-Dark inspired, single primary accent)
BG_ROOT = "#0d1117"
BG_CARD = "#161b22"
BG_ELEVATED = "#1f2630"
BG_INPUT = "#0b0f14"
BORDER = "#30363d"
FG_TEXT = "#e6edf3"
FG_MUTED = "#8b949e"
ACCENT = "#3b82f6"
ACCENT_HOVER = "#2563eb"
SUCCESS = "#22c55e"
WARNING = "#f59e0b"
DANGER = "#ef4444"
BTN_NEUTRAL = "#21262d"
BTN_NEUTRAL_HOVER = "#30363d"


def make_card(parent: tk.Misc, padx: int = 16, pady: int = 14) -> tk.Frame:
    """Create a flat slate card with a crisp 1px hairline border."""
    return tk.Frame(
        parent,
        bg=BG_CARD,
        highlightbackground=BORDER,
        highlightthickness=1,
        padx=padx,
        pady=pady,
    )


def make_button(
    parent: tk.Misc,
    text: str,
    command: Callable[[], None],
    variant: str = "secondary",
    width: Optional[int] = None,
    pady: int = 7,
) -> tk.Button:
    """Create a flat modern button: 'primary', 'secondary', 'danger', or 'ghost'."""
    if variant == "primary":
        bg, hover, fg = ACCENT, ACCENT_HOVER, "#ffffff"
    elif variant == "danger":
        bg, hover, fg = "#2a1618", "#3f1c20", "#f87171"
    elif variant == "ghost":
        bg, hover, fg = BG_CARD, BG_ELEVATED, FG_MUTED
    else:
        bg, hover, fg = BTN_NEUTRAL, BTN_NEUTRAL_HOVER, FG_TEXT

    kwargs = {}
    if width is not None:
        kwargs["width"] = width

    btn = tk.Button(
        parent,
        text=text,
        command=command,
        bg=bg,
        fg=fg,
        activebackground=hover,
        activeforeground=fg,
        relief=tk.FLAT,
        bd=0,
        highlightthickness=1 if variant in ("secondary", "danger") else 0,
        highlightbackground=BORDER if variant == "secondary" else "#5c262b",
        font=("Segoe UI", 9, "bold" if variant == "primary" else "normal"),
        padx=14,
        pady=pady,
        cursor="hand2",
        **kwargs,
    )
    btn.bind("<Enter>", lambda _e: btn.configure(bg=hover))
    btn.bind("<Leave>", lambda _e: btn.configure(bg=bg))
    return btn


class ModernToggle(tk.Frame):
    """Compact pill toggle switch replacing blocky default Tkinter checkboxes."""

    def __init__(
        self,
        parent: tk.Misc,
        label: str,
        variable: tk.BooleanVar,
        subtitle: str = "",
        command: Optional[Callable[[bool], None]] = None,
        bg: str = BG_CARD,
    ) -> None:
        super().__init__(parent, bg=bg)
        self.variable = variable
        self._command = command
        self._bg = bg

        text_col = tk.Frame(self, bg=bg)
        text_col.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Label(text_col, text=label, bg=bg, fg=FG_TEXT, font=("Segoe UI", 9), anchor=tk.W).pack(anchor=tk.W)
        if subtitle:
            tk.Label(text_col, text=subtitle, bg=bg, fg=FG_MUTED, font=("Segoe UI", 8), anchor=tk.W).pack(anchor=tk.W)

        self.canvas = tk.Canvas(self, width=40, height=22, bg=bg, highlightthickness=0, cursor="hand2")
        self.canvas.pack(side=tk.RIGHT, padx=(12, 0))
        self.canvas.bind("<Button-1>", self._toggle)
        self.variable.trace_add("write", lambda *_: self._draw())
        self._draw()

    def _toggle(self, _event=None) -> None:
        new_val = not bool(self.variable.get())
        self.variable.set(new_val)
        if self._command is not None:
            self._command(new_val)

    def _draw(self) -> None:
        self.canvas.delete("all")
        on = bool(self.variable.get())
        track_color = ACCENT if on else "#30363d"
        # Pill track
        self.canvas.create_oval(1, 2, 19, 20, fill=track_color, outline="")
        self.canvas.create_oval(21, 2, 39, 20, fill=track_color, outline="")
        self.canvas.create_rectangle(10, 2, 30, 20, fill=track_color, outline="")
        # Thumb
        kx = 22 if on else 4
        self.canvas.create_oval(kx, 4, kx + 14, 18, fill="#ffffff", outline="")


class ModernSlider(tk.Frame):
    """Slim custom slider with filled accent track and crisp right-aligned value label."""

    def __init__(
        self,
        parent: tk.Misc,
        label: str,
        variable: tk.Variable,
        from_: float,
        to: float,
        step: float = 0.05,
        fmt: str = "{:.2f}",
        bg: str = BG_CARD,
    ) -> None:
        super().__init__(parent, bg=bg)
        self.variable = variable
        self._from = float(from_)
        self._to = float(to)
        self._step = float(step)
        self._fmt = fmt
        self._bg = bg

        top = tk.Frame(self, bg=bg)
        top.pack(fill=tk.X)
        tk.Label(top, text=label, bg=bg, fg=FG_TEXT, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.val_lbl = tk.Label(top, text="", bg=bg, fg=ACCENT, font=("Segoe UI", 9, "bold"))
        self.val_lbl.pack(side=tk.RIGHT)

        self.canvas = tk.Canvas(self, height=22, bg=bg, highlightthickness=0, cursor="hand2")
        self.canvas.pack(fill=tk.X, pady=(2, 0))
        self.canvas.bind("<Configure>", lambda _e: self._draw())
        self.canvas.bind("<Button-1>", self._on_pointer)
        self.canvas.bind("<B1-Motion>", self._on_pointer)
        self.variable.trace_add("write", lambda *_: self._draw())
        self._draw()

    def _on_pointer(self, event) -> None:
        w = max(1, self.canvas.winfo_width() - 16)
        ratio = max(0.0, min(1.0, (event.x - 8) / float(w)))
        raw = self._from + ratio * (self._to - self._from)
        if self._step > 0:
            snapped = round(raw / self._step) * self._step
        else:
            snapped = raw
        snapped = max(self._from, min(self._to, snapped))
        if isinstance(self.variable, tk.IntVar):
            self.variable.set(int(round(snapped)))
        else:
            self.variable.set(round(snapped, 4))

    def _draw(self) -> None:
        self.canvas.delete("all")
        try:
            val = float(self.variable.get())
        except Exception:
            val = self._from
        val = max(self._from, min(self._to, val))
        self.val_lbl.configure(text=self._fmt.format(val))

        total_w = max(40, self.canvas.winfo_width())
        pad = 8
        track_w = total_w - 2 * pad
        cy = 11
        ratio = (val - self._from) / max(1e-9, self._to - self._from)
        kx = pad + ratio * track_w

        # Background rail
        self.canvas.create_line(pad, cy, pad + track_w, cy, fill="#30363d", width=4, capstyle=tk.ROUND)
        # Filled active rail
        self.canvas.create_line(pad, cy, kx, cy, fill=ACCENT, width=4, capstyle=tk.ROUND)
        # Knob
        self.canvas.create_oval(kx - 7, cy - 7, kx + 7, cy + 7, fill="#ffffff", outline=ACCENT, width=2)


def ask_pin_dialog(parent: tk.Misc, app_cfg: "AppConfig", title: str = "Helper PIN Required") -> bool:
    """Prompt for the Helper/Developer PIN if protection is enabled. Returns True when authorized."""
    if not app_cfg.pin_protection_enabled:
        return True
    from app.launcher.app_config import PinManager

    result = {"ok": False}
    dlg = tk.Toplevel(parent)
    dlg.title(title)
    dlg.geometry("320x190")
    dlg.resizable(False, False)
    dlg.configure(bg=BG_CARD)
    dlg.transient(parent)
    dlg.grab_set()

    tk.Label(dlg, text=title, bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 11, "bold")).pack(pady=(18, 4))
    tk.Label(dlg, text="Enter your 4–6 digit Helper PIN", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8)).pack()

    var_pin = tk.StringVar()
    entry = tk.Entry(
        dlg, textvariable=var_pin, show="•", justify="center",
        bg=BG_INPUT, fg=FG_TEXT, insertbackground=FG_TEXT,
        relief=tk.FLAT, highlightthickness=1, highlightbackground=BORDER,
        font=("Segoe UI", 13, "bold"), width=12,
    )
    entry.pack(pady=12, ipady=4)
    entry.focus_set()

    lbl_err = tk.Label(dlg, text="", bg=BG_CARD, fg=DANGER, font=("Segoe UI", 8))
    lbl_err.pack()

    def _submit(_event=None) -> None:
        if PinManager.verify_pin(app_cfg, var_pin.get()):
            result["ok"] = True
            dlg.destroy()
        else:
            lbl_err.configure(text="Incorrect PIN. Try again.")
            var_pin.set("")

    entry.bind("<Return>", _submit)
    btn_row = tk.Frame(dlg, bg=BG_CARD)
    btn_row.pack(pady=8)
    make_button(btn_row, "Cancel", dlg.destroy, variant="secondary", pady=5).pack(side=tk.LEFT, padx=4)
    make_button(btn_row, "Unlock", _submit, variant="primary", pady=5).pack(side=tk.LEFT, padx=4)

    dlg.wait_window()
    return result["ok"]


def prompt_set_pin_dialog(parent: tk.Misc, app_cfg: "AppConfig") -> bool:
    """Modal dialog to create or update the 4–6 digit Helper/Developer PIN."""
    from app.launcher.app_config import PinManager
    result = {"ok": False}
    dlg = tk.Toplevel(parent)
    dlg.title("Set Helper PIN")
    dlg.geometry("340x245")
    dlg.resizable(False, False)
    dlg.configure(bg=BG_CARD)
    dlg.transient(parent)
    dlg.grab_set()

    tk.Label(dlg, text="Configure Helper PIN", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 11, "bold")).pack(pady=(16, 4))
    tk.Label(dlg, text="Choose a 4–6 digit PIN to protect settings & results", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8)).pack()

    form = tk.Frame(dlg, bg=BG_CARD)
    form.pack(pady=12)
    tk.Label(form, text="New PIN:", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 9), width=12, anchor=tk.W).grid(row=0, column=0, pady=4)
    var1 = tk.StringVar()
    e1 = tk.Entry(form, textvariable=var1, show="•", bg=BG_INPUT, fg=FG_TEXT, insertbackground=FG_TEXT, relief=tk.FLAT, highlightthickness=1, highlightbackground=BORDER, width=14)
    e1.grid(row=0, column=1, pady=4, ipady=3)
    e1.focus_set()

    tk.Label(form, text="Confirm PIN:", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 9), width=12, anchor=tk.W).grid(row=1, column=0, pady=4)
    var2 = tk.StringVar()
    e2 = tk.Entry(form, textvariable=var2, show="•", bg=BG_INPUT, fg=FG_TEXT, insertbackground=FG_TEXT, relief=tk.FLAT, highlightthickness=1, highlightbackground=BORDER, width=14)
    e2.grid(row=1, column=1, pady=4, ipady=3)

    lbl_err = tk.Label(dlg, text="", bg=BG_CARD, fg=DANGER, font=("Segoe UI", 8))
    lbl_err.pack()

    def _save(_event=None) -> None:
        if var1.get().strip() != var2.get().strip():
            lbl_err.configure(text="PIN entries do not match.")
            return
        ok, msg = PinManager.set_pin(app_cfg, var1.get())
        if not ok:
            lbl_err.configure(text=msg)
            return
        result["ok"] = True
        dlg.destroy()

    e2.bind("<Return>", _save)
    btn_row = tk.Frame(dlg, bg=BG_CARD)
    btn_row.pack(pady=8)
    make_button(btn_row, "Cancel", dlg.destroy, variant="secondary", pady=5).pack(side=tk.LEFT, padx=4)
    make_button(btn_row, "Save PIN", _save, variant="primary", pady=5).pack(side=tk.LEFT, padx=4)

    dlg.wait_window()
    return result["ok"]
