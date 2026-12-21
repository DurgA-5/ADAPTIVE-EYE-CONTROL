"""AdaptiveEye - Helper-Assisted First-Time Setup Wizard.

Guides a helper through initial laptop configuration:
  1. System Readiness Check (camera, model weights, screen)
  2. Authorized User Registration (graphical consent + clean enrollment)
  3. Helper PIN (recommended, skippable) & Windows Auto-Start Preferences
  4. Optional Calibration & Finish
"""

from pathlib import Path
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox
from typing import Optional

from app.face_verification.enrollment import FaceEnrollmentManager
from app.gui.widgets import (
    ACCENT,
    BG_CARD,
    BG_INPUT,
    BG_ROOT,
    BORDER,
    FG_MUTED,
    FG_TEXT,
    SUCCESS,
    WARNING,
    ModernToggle,
    make_button,
    make_card,
    prompt_set_pin_dialog,
)
from app.launcher.app_config import AppConfig, WindowsStartupManager


class SetupWizardWindow:
    """Clean 4-step Tkinter onboarding wizard for first-time AdaptiveEye setup."""

    def __init__(self, root: tk.Tk, app_config: Optional[AppConfig] = None) -> None:
        self.root = root
        self.app_cfg = app_config or AppConfig.from_yaml()
        self.startup_mgr = WindowsStartupManager()
        self.step = 0
        self.completed = False

        self.var_user_name = tk.StringVar(value=self._initial_user_name())
        self.var_autostart = tk.BooleanVar(value=self.app_cfg.auto_start_on_boot or True)
        self.var_gate = tk.BooleanVar(value=True)
        self.var_hide_markings = tk.BooleanVar(value=not self.app_cfg.show_debug_overlay)

        self.root.title("AdaptiveEye — First-Time Setup")
        self.root.geometry("620x500")
        self.root.resizable(False, False)
        self.root.configure(bg=BG_ROOT)

        self._build_shell()
        self._render_step()

    @staticmethod
    def _initial_user_name() -> str:
        try:
            prof = FaceEnrollmentManager().get_enrolled_profile()
            if prof is not None:
                return prof.user_name
        except Exception:
            pass
        return "Authorized User"

    def _build_shell(self) -> None:
        header = tk.Frame(self.root, bg=BG_ROOT, padx=24, pady=18)
        header.pack(fill=tk.X)
        tk.Label(header, text="AdaptiveEye Setup", bg=BG_ROOT, fg=ACCENT, font=("Segoe UI", 16, "bold")).pack(anchor=tk.W)
        self.lbl_step = tk.Label(header, text="Step 1 of 4", bg=BG_ROOT, fg=FG_MUTED, font=("Segoe UI", 9))
        self.lbl_step.pack(anchor=tk.W, pady=(2, 0))

        self.content = make_card(self.root, padx=22, pady=18)
        self.content.pack(fill=tk.BOTH, expand=True, padx=24, pady=(0, 12))

        footer = tk.Frame(self.root, bg=BG_ROOT, padx=24, pady=14)
        footer.pack(fill=tk.X)
        self.btn_back = make_button(footer, "Back", self._prev_step, variant="secondary")
        self.btn_back.pack(side=tk.LEFT)
        self.btn_next = make_button(footer, "Next", self._next_step, variant="primary")
        self.btn_next.pack(side=tk.RIGHT)

    def _clear_content(self) -> None:
        for child in self.content.winfo_children():
            child.destroy()

    def _render_step(self) -> None:
        self._clear_content()
        self.lbl_step.configure(text=f"Step {self.step + 1} of 4")
        self.btn_back.configure(state=tk.DISABLED if self.step == 0 else tk.NORMAL)

        if self.step == 0:
            self.btn_next.configure(text="Next")
            self._render_step_check()
        elif self.step == 1:
            self.btn_next.configure(text="Next")
            self._render_step_enroll()
        elif self.step == 2:
            self.btn_next.configure(text="Next")
            self._render_step_security()
        else:
            self.btn_next.configure(text="Finish & Launch")
            self._render_step_finish()

    def _render_step_check(self) -> None:
        tk.Label(self.content, text="1. System Readiness Check", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 12, "bold")).pack(anchor=tk.W, pady=(0, 6))
        tk.Label(
            self.content,
            text="A helper will register the authorized user and configure startup security.",
            bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9),
        ).pack(anchor=tk.W, pady=(0, 16))

        weights_ok = Path("models/weights/w600k_r50.onnx").exists()
        enrolled_prof = FaceEnrollmentManager().get_enrolled_profile()
        checks = [
            ("ArcFace Biometric Model", "Ready" if weights_ok else "Missing (models/weights/w600k_r50.onnx)", weights_ok),
            ("Lighting & Recovery Configs", "Ready" if Path("config/lighting_config.yaml").exists() else "Defaults", True),
            ("Enrolled Authorized User", f"Enrolled: {enrolled_prof.user_name}" if enrolled_prof else "Not enrolled yet (Step 2)", enrolled_prof is not None),
        ]
        for label, status, ok in checks:
            row = tk.Frame(self.content, bg=BG_INPUT, highlightbackground=BORDER, highlightthickness=1, padx=12, pady=10)
            row.pack(fill=tk.X, pady=4)
            tk.Label(row, text=label, bg=BG_INPUT, fg=FG_TEXT, font=("Segoe UI", 9)).pack(side=tk.LEFT)
            tk.Label(row, text=status, bg=BG_INPUT, fg=SUCCESS if ok else WARNING, font=("Segoe UI", 9, "bold")).pack(side=tk.RIGHT)

    def _render_step_enroll(self) -> None:
        tk.Label(self.content, text="2. Register Authorized User", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 12, "bold")).pack(anchor=tk.W, pady=(0, 6))
        tk.Label(
            self.content,
            text="Only the registered person can unlock and control this laptop with their eyes.\nAsk any helper standing nearby to step out of the camera view during capture.",
            bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9), justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(0, 14))

        tk.Label(self.content, text="Authorized User Name", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8)).pack(anchor=tk.W)
        tk.Entry(
            self.content, textvariable=self.var_user_name, bg=BG_INPUT, fg=FG_TEXT,
            insertbackground=FG_TEXT, relief=tk.FLAT, highlightthickness=1,
            highlightbackground=BORDER, font=("Segoe UI", 10),
        ).pack(fill=tk.X, ipady=6, pady=(4, 14))

        self.lbl_enroll_status = tk.Label(self.content, text="", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9))
        self.lbl_enroll_status.pack(anchor=tk.W, pady=(0, 10))
        self._update_enroll_status()

        make_button(self.content, "Start Face Enrollment", self._run_enroll, variant="primary").pack(anchor=tk.W)

    def _update_enroll_status(self) -> None:
        if not hasattr(self, "lbl_enroll_status") or not self.lbl_enroll_status.winfo_exists():
            return
        prof = FaceEnrollmentManager().get_enrolled_profile()
        if prof is not None:
            self.lbl_enroll_status.configure(text=f"Status: Enrolled as '{prof.user_name}' ({prof.num_samples} samples)", fg=SUCCESS)
        else:
            self.lbl_enroll_status.configure(text="Status: Waiting for face enrollment", fg=WARNING)

    def _run_enroll(self) -> None:
        name = self.var_user_name.get().strip() or "Authorized User"
        agreed = messagebox.askyesno(
            "Biometric Enrollment Consent",
            f"AdaptiveEye will capture local face samples for '{name}' to create an encrypted/local ArcFace template strictly on this laptop.\n\nYou can delete it anytime.\n\nDo you consent to proceed?",
            parent=self.root,
        )
        if not agreed:
            return
        self.lbl_enroll_status.configure(text="Capturing face samples — check the camera window...", fg=ACCENT)

        def _worker() -> None:
            if getattr(sys, "frozen", False):
                cmd = [sys.executable, "enroll", "--name", name, "--consent-given"]
            else:
                cmd = [sys.executable, "-u", "main.py", "enroll", "--name", name, "--consent-given"]
            rc = subprocess.call(cmd)
            self.root.after(0, lambda: self._on_enroll_done(rc))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_enroll_done(self, rc: int) -> None:
        self._update_enroll_status()
        if rc != 0:
            messagebox.showwarning("Enrollment Incomplete", "Face enrollment did not finish. Please try again with good lighting and one face in view.", parent=self.root)

    def _render_step_security(self) -> None:
        tk.Label(self.content, text="3. Startup, Security & Display", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 12, "bold")).pack(anchor=tk.W, pady=(0, 12))

        ModernToggle(
            self.content,
            "Start automatically when Windows starts",
            self.var_autostart,
            subtitle="Adds a reversible per-user launcher to the Windows Startup folder.",
        ).pack(fill=tk.X, pady=8)

        ModernToggle(
            self.content,
            "Require face verification before eye control starts",
            self.var_gate,
            subtitle="Recommended: cursor stays locked until the authorized user is verified.",
        ).pack(fill=tk.X, pady=8)

        ModernToggle(
            self.content,
            "Keep frontend clean (hide face tracking markings)",
            self.var_hide_markings,
            subtitle="All tracking runs in the background. Press [V] anytime to view markings.",
        ).pack(fill=tk.X, pady=8)

        pin_row = tk.Frame(self.content, bg=BG_INPUT, highlightbackground=BORDER, highlightthickness=1, padx=12, pady=10)
        pin_row.pack(fill=tk.X, pady=(14, 4))
        self.lbl_pin_state = tk.Label(
            pin_row,
            text="Helper PIN: Enabled (Recommended)" if self.app_cfg.pin_protection_enabled else "Helper PIN: Optional (Not Set)",
            bg=BG_INPUT,
            fg=SUCCESS if self.app_cfg.pin_protection_enabled else WARNING,
            font=("Segoe UI", 9, "bold"),
        )
        self.lbl_pin_state.pack(side=tk.LEFT)
        make_button(pin_row, "Set / Change PIN", self._set_pin, variant="secondary", pady=4).pack(side=tk.RIGHT)

    def _set_pin(self) -> None:
        if prompt_set_pin_dialog(self.root, self.app_cfg):
            self.lbl_pin_state.configure(text="Helper PIN: Enabled (Recommended)", fg=SUCCESS)

    def _render_step_finish(self) -> None:
        tk.Label(self.content, text="4. Ready to Go", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 12, "bold")).pack(anchor=tk.W, pady=(0, 6))
        tk.Label(
            self.content,
            text="Optionally run 9-point screen calibration now for maximum gaze precision,\nor click Finish & Launch to open the Verification Gate immediately.",
            bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9), justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(0, 18))

        make_button(
            self.content,
            "Run 9-Point Calibration (Optional)",
            lambda: threading.Thread(
                target=lambda: subprocess.call(
                    [sys.executable, "calibrate"] if getattr(sys, "frozen", False) else [sys.executable, "-u", "main.py", "calibrate"]
                ),
                daemon=True,
            ).start(),
            variant="secondary",
        ).pack(anchor=tk.W, pady=(0, 16))

        summary = make_card(self.content, padx=14, pady=10)
        summary.pack(fill=tk.X)
        items = [
            f"Auto-start on boot: {'ON' if self.var_autostart.get() else 'OFF'}",
            f"Startup Verification Gate: {'ON' if self.var_gate.get() else 'OFF'}",
            f"Frontend Debug Markings: {'HIDDEN (Background Only)' if self.var_hide_markings.get() else 'VISIBLE'}",
            f"Helper PIN Protection: {'ENABLED' if self.app_cfg.pin_protection_enabled else 'SKIPPED'}",
        ]
        for line in items:
            tk.Label(summary, text="•  " + line, bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 9)).pack(anchor=tk.W, pady=2)

    def _prev_step(self) -> None:
        if self.step > 0:
            self.step -= 1
            self._render_step()

    def _next_step(self) -> None:
        if self.step < 3:
            self.step += 1
            self._render_step()
            return

        # Finish & persist
        self.app_cfg.setup_completed = True
        self.app_cfg.auto_start_on_boot = bool(self.var_autostart.get())
        self.app_cfg.require_verification_gate = bool(self.var_gate.get())
        self.app_cfg.show_debug_overlay = not bool(self.var_hide_markings.get())
        self.app_cfg.to_yaml()
        self.startup_mgr.set_enabled(self.app_cfg.auto_start_on_boot)
        self.completed = True
        self.root.destroy()


def run_setup_wizard() -> bool:
    """Launch the first-time helper setup wizard. Returns True if finished."""
    root = tk.Tk()
    wiz = SetupWizardWindow(root)
    root.mainloop()
    return wiz.completed
