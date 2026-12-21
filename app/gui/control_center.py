"""AdaptiveEye - Module 17: Modern Minimal Desktop Settings & Control Center.

Redesigned with a calm, uncluttered dark slate palette (#0d1117 / #161b22 / #3b82f6),
custom slim sliders & toggle switches, a collapsible console drawer, graphical consent
dialog for reliable face enrollment, and full App/Startup/Helper-PIN management.
"""

import os
import queue
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk
from typing import Optional

from app.face_verification.enrollment import FaceEnrollmentManager
from app.gui.config_store import (
    GUISettings,
    GUISettingsController,
    SubsystemProcessRunner,
)
from app.gui.widgets import (
    ACCENT,
    BG_CARD,
    BG_ELEVATED,
    BG_INPUT,
    BG_ROOT,
    BORDER,
    FG_MUTED,
    FG_TEXT,
    SUCCESS,
    WARNING,
    ModernSlider,
    ModernToggle,
    ask_pin_dialog,
    make_button,
    make_card,
    prompt_set_pin_dialog,
)
from app.launcher.app_config import AppConfig, PinManager, WindowsStartupManager


class AdaptiveEyeControlCenter:
    """Clean, minimal desktop control center and settings interface."""

    def __init__(self, root: tk.Tk, controller: Optional[GUISettingsController] = None) -> None:
        self.root = root
        self.controller = controller or GUISettingsController()
        self.app_cfg = AppConfig.from_yaml()
        self.startup_mgr = WindowsStartupManager()
        self.log_queue: "queue.Queue[str]" = queue.Queue()
        self.runner = SubsystemProcessRunner(self.log_queue)
        self.settings = self.controller.load_settings()
        self._console_open = False

        self.root.title("AdaptiveEye — Control Center")
        self.root.geometry("920x600")
        self.root.minsize(820, 520)
        self.root.configure(bg=BG_ROOT)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._configure_styles()
        self._init_vars()
        self._build_layout()
        self._refresh_identity_status()
        self._refresh_benchmark_summary()
        self._poll_logs()

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("App.TNotebook", background=BG_ROOT, borderwidth=0)
        style.configure(
            "App.TNotebook.Tab",
            background=BG_CARD,
            foreground=FG_MUTED,
            padding=(14, 7),
            font=("Segoe UI", 9),
            borderwidth=0,
        )
        style.map(
            "App.TNotebook.Tab",
            background=[("selected", BG_ELEVATED)],
            foreground=[("selected", FG_TEXT)],
        )
        style.configure("App.TCombobox", fieldbackground=BG_INPUT, background=BG_ELEVATED, foreground=FG_TEXT)
        style.map(
            "App.TCombobox",
            fieldbackground=[("readonly", BG_INPUT)],
            foreground=[("readonly", FG_TEXT)],
            selectbackground=[("readonly", BG_INPUT)],
            selectforeground=[("readonly", FG_TEXT)],
        )

    def _init_vars(self) -> None:
        s = self.settings
        initial_name = "Authorized User"
        try:
            prof = FaceEnrollmentManager().get_enrolled_profile()
            if prof is not None:
                initial_name = prof.user_name
        except Exception:
            pass

        self.var_enroll_name = tk.StringVar(value=initial_name)
        self.var_speed = tk.DoubleVar(value=s.speed_multiplier)
        self.var_sens_x = tk.DoubleVar(value=s.sensitivity_x)
        self.var_sens_y = tk.DoubleVar(value=s.sensitivity_y)
        self.var_approach = tk.StringVar(value=s.estimation_approach)
        self.var_invert_x = tk.BooleanVar(value=s.invert_x)

        self.var_ear = tk.DoubleVar(value=s.ear_threshold)
        self.var_blink_ms = tk.DoubleVar(value=s.min_blink_duration_ms)
        self.var_dbl_ms = tk.DoubleVar(value=s.double_click_window_ms)
        self.var_sound = tk.BooleanVar(value=s.enable_sound_feedback)
        self.var_tilt_scroll = tk.BooleanVar(value=s.enable_head_tilt_scrolling)
        self.var_tilt_deg = tk.DoubleVar(value=s.head_tilt_pitch_threshold_deg)
        self.var_scroll_ms = tk.DoubleVar(value=s.scroll_interval_ms)

        self.var_lighting = tk.BooleanVar(value=s.enable_lighting)
        self.var_clahe = tk.BooleanVar(value=s.enable_clahe)
        self.var_glare = tk.BooleanVar(value=s.enable_glare_suppression)
        self.var_brightness = tk.DoubleVar(value=s.target_brightness)
        self.var_recovery = tk.BooleanVar(value=s.enable_recovery)
        self.var_occ_frames = tk.IntVar(value=s.occlusion_hold_frames)
        self.var_max_jump = tk.DoubleVar(value=s.max_gaze_jump_px)
        self.var_profiling = tk.BooleanVar(value=s.enable_profiling)

        # App & Startup Security vars
        self.var_autostart = tk.BooleanVar(value=self.app_cfg.auto_start_on_boot)
        self.var_gate = tk.BooleanVar(value=self.app_cfg.require_verification_gate)
        self.var_gate_frames = tk.IntVar(value=self.app_cfg.verification_required_frames)
        self.var_launch_mode = tk.StringVar(value=self.app_cfg.default_launch_mode)
        self.var_show_debug = tk.BooleanVar(value=self.app_cfg.show_debug_overlay)

    def _build_layout(self) -> None:
        # Clean Minimal Header
        header = tk.Frame(self.root, bg=BG_ROOT, padx=20, pady=14)
        header.pack(fill=tk.X)

        left_h = tk.Frame(header, bg=BG_ROOT)
        left_h.pack(side=tk.LEFT)
        tk.Label(left_h, text="AdaptiveEye", bg=BG_ROOT, fg=FG_TEXT, font=("Segoe UI", 16, "bold")).pack(anchor=tk.W)
        tk.Label(left_h, text="Eye-Controlled Windows Desktop  •  Settings & Launch", bg=BG_ROOT, fg=FG_MUTED, font=("Segoe UI", 8)).pack(anchor=tk.W)

        badges = tk.Frame(header, bg=BG_ROOT)
        badges.pack(side=tk.RIGHT)
        self.lbl_identity = tk.Label(
            badges, text="—", bg=BG_CARD, fg=FG_MUTED, padx=10, pady=5,
            highlightbackground=BORDER, highlightthickness=1, font=("Segoe UI", 8, "bold"),
        )
        self.lbl_identity.pack(side=tk.LEFT, padx=(0, 8))
        self.lbl_status = tk.Label(
            badges, text="IDLE", bg=BG_CARD, fg=SUCCESS, padx=10, pady=5,
            highlightbackground=BORDER, highlightthickness=1, font=("Segoe UI", 8, "bold"),
        )
        self.lbl_status.pack(side=tk.LEFT)

        # Body: Calm Left Sidebar + Clean Tabbed Settings Card
        body = tk.Frame(self.root, bg=BG_ROOT, padx=20)
        body.pack(fill=tk.BOTH, expand=True)

        sidebar = make_card(body, padx=14, pady=14)
        sidebar.configure(width=235)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))
        sidebar.pack_propagate(False)

        tk.Label(sidebar, text="Actions", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8, "bold")).pack(anchor=tk.W, pady=(0, 8))
        make_button(sidebar, "Start Eye Control", self._launch_control, variant="primary").pack(fill=tk.X, pady=(0, 6))
        make_button(sidebar, "Stop Session", self._stop_active, variant="danger").pack(fill=tk.X, pady=(0, 14))

        tk.Frame(sidebar, bg=BORDER, height=1).pack(fill=tk.X, pady=(0, 12))
        tk.Label(sidebar, text="Authorized User Name", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8)).pack(anchor=tk.W)
        tk.Entry(
            sidebar, textvariable=self.var_enroll_name, bg=BG_INPUT, fg=FG_TEXT,
            insertbackground=FG_TEXT, relief=tk.FLAT, highlightthickness=1,
            highlightbackground=BORDER, font=("Segoe UI", 9),
        ).pack(fill=tk.X, ipady=4, pady=(3, 6))
        make_button(sidebar, "Enroll / Re-enroll Face", self._launch_enroll, variant="secondary", pady=6).pack(fill=tk.X, pady=2)
        make_button(sidebar, "Verification Gate", lambda: self._launch("gate"), variant="secondary", pady=6).pack(fill=tk.X, pady=2)
        make_button(sidebar, "9-Point Calibrate", lambda: self._launch("calibrate"), variant="secondary", pady=6).pack(fill=tk.X, pady=2)

        tk.Frame(sidebar, bg=BORDER, height=1).pack(fill=tk.X, pady=12)
        make_button(sidebar, "Developer Dashboard", self._open_developer_dashboard, variant="secondary", pady=6).pack(fill=tk.X, pady=2)
        make_button(sidebar, "Lighting Preview", lambda: self._launch("lighting"), variant="ghost", pady=5).pack(fill=tk.X, pady=2)
        make_button(sidebar, "Open Reports Folder", self._open_reports_folder, variant="ghost", pady=5).pack(fill=tk.X, pady=2)

        # Right: Clean Settings Notebook
        right_col = tk.Frame(body, bg=BG_ROOT)
        right_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        notebook = ttk.Notebook(right_col, style="App.TNotebook")
        notebook.pack(fill=tk.BOTH, expand=True)

        tab_cursor = make_card(notebook, padx=18, pady=14)
        tab_blink = make_card(notebook, padx=18, pady=14)
        tab_sys = make_card(notebook, padx=18, pady=14)
        tab_app = make_card(notebook, padx=18, pady=14)

        notebook.add(tab_cursor, text="Cursor & Gaze")
        notebook.add(tab_blink, text="Blink & Scroll")
        notebook.add(tab_sys, text="Lighting & Recovery")
        notebook.add(tab_app, text="App & Security")

        # Tab 1: Cursor & Gaze
        ModernSlider(tab_cursor, "Cursor Speed Multiplier", self.var_speed, 0.20, 1.50, 0.05, "{:.2f}x").pack(fill=tk.X, pady=6)
        ModernSlider(tab_cursor, "Horizontal Sensitivity (X)", self.var_sens_x, 0.80, 2.50, 0.05, "{:.2f}").pack(fill=tk.X, pady=6)
        ModernSlider(tab_cursor, "Vertical Sensitivity (Y)", self.var_sens_y, 0.80, 2.50, 0.05, "{:.2f}").pack(fill=tk.X, pady=6)
        mode_row = tk.Frame(tab_cursor, bg=BG_CARD)
        mode_row.pack(fill=tk.X, pady=10)
        tk.Label(mode_row, text="Tracking Mode", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        ttk.Combobox(mode_row, textvariable=self.var_approach, values=["compound", "pure_iris"], state="readonly", width=16, style="App.TCombobox").pack(side=tk.RIGHT)
        ModernToggle(tab_cursor, "Invert Horizontal X", self.var_invert_x, subtitle="Matches natural mirror direction (look left → cursor left).").pack(fill=tk.X, pady=8)

        # Tab 2: Blink & Scroll
        ModernSlider(tab_blink, "Blink EAR Threshold", self.var_ear, 0.14, 0.26, 0.005, "{:.3f}").pack(fill=tk.X, pady=4)
        ModernSlider(tab_blink, "Min Single-Click Duration", self.var_blink_ms, 120, 350, 10, "{:.0f} ms").pack(fill=tk.X, pady=4)
        ModernSlider(tab_blink, "Double-Click Window", self.var_dbl_ms, 400, 900, 25, "{:.0f} ms").pack(fill=tk.X, pady=4)
        ModernSlider(tab_blink, "Head-Tilt Pitch Threshold", self.var_tilt_deg, 5.0, 18.0, 0.5, "{:.1f}°").pack(fill=tk.X, pady=4)
        ModernSlider(tab_blink, "Scroll Tick Interval", self.var_scroll_ms, 30, 150, 5, "{:.0f} ms").pack(fill=tk.X, pady=4)
        ModernToggle(tab_blink, "Head-Tilt Scrolling", self.var_tilt_scroll).pack(fill=tk.X, pady=(10, 4))
        ModernToggle(tab_blink, "Audio Click Feedback", self.var_sound).pack(fill=tk.X, pady=4)

        # Tab 3: Lighting & Recovery
        ModernSlider(tab_sys, "Target Brightness (LAB L)", self.var_brightness, 70, 170, 2, "{:.0f}").pack(fill=tk.X, pady=4)
        ModernSlider(tab_sys, "Occlusion Hold Frames", self.var_occ_frames, 2, 15, 1, "{:.0f} f").pack(fill=tk.X, pady=4)
        ModernSlider(tab_sys, "Max Gaze Jump Filter", self.var_max_jump, 300, 1000, 25, "{:.0f} px").pack(fill=tk.X, pady=4)
        ModernToggle(tab_sys, "Adaptive Lighting & Contrast", self.var_lighting).pack(fill=tk.X, pady=4)
        ModernToggle(tab_sys, "CLAHE Eye Contrast Boost", self.var_clahe).pack(fill=tk.X, pady=4)
        ModernToggle(tab_sys, "Glare Suppression (Glasses)", self.var_glare).pack(fill=tk.X, pady=4)
        ModernToggle(tab_sys, "Self-Healing Camera & Occlusion Recovery", self.var_recovery).pack(fill=tk.X, pady=4)
        ModernToggle(tab_sys, "Performance Telemetry Profiling", self.var_profiling).pack(fill=tk.X, pady=4)

        # Tab 4: App & Security
        ModernToggle(tab_app, "Start automatically on Windows login", self.var_autostart, subtitle="Creates a reversible launcher in your Windows Startup folder.").pack(fill=tk.X, pady=6)
        ModernToggle(tab_app, "Require strict verification gate on startup", self.var_gate, subtitle="Blocks cursor control until the authorized face is verified.").pack(fill=tk.X, pady=6)
        ModernToggle(tab_app, "Show face debug markings on live preview", self.var_show_debug, subtitle="OFF = clean frontend; tracking still runs in background ([V] toggles live).").pack(fill=tk.X, pady=6)
        ModernSlider(tab_app, "Required Verified Frames to Unlock", self.var_gate_frames, 2, 15, 1, "{:.0f} f").pack(fill=tk.X, pady=6)

        lrow = tk.Frame(tab_app, bg=BG_CARD)
        lrow.pack(fill=tk.X, pady=6)
        tk.Label(lrow, text="Default Launch Mode", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        ttk.Combobox(lrow, textvariable=self.var_launch_mode, values=["gate", "control_center", "developer"], state="readonly", width=16, style="App.TCombobox").pack(side=tk.RIGHT)

        sec_row = tk.Frame(tab_app, bg=BG_CARD)
        sec_row.pack(fill=tk.X, pady=(12, 0))
        self.lbl_pin = tk.Label(sec_row, text="", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8))
        self.lbl_pin.pack(side=tk.LEFT)
        self._update_pin_label()
        make_button(sec_row, "Disable PIN", self._disable_pin, variant="ghost", pady=4).pack(side=tk.RIGHT, padx=(6, 0))
        make_button(sec_row, "Set / Change PIN", self._set_pin, variant="secondary", pady=4).pack(side=tk.RIGHT)

        util_row = tk.Frame(tab_app, bg=BG_CARD)
        util_row.pack(fill=tk.X, pady=(10, 0))
        make_button(util_row, "Re-run Setup Wizard", self._open_wizard, variant="secondary", pady=4).pack(side=tk.LEFT, padx=(0, 8))
        make_button(util_row, "Delete Enrolled User", self._delete_identity, variant="danger", pady=4).pack(side=tk.LEFT)

        # Clean Bottom Footer Bar (Save + Latest Metrics + Collapsible Console toggle)
        footer = tk.Frame(self.root, bg=BG_ROOT, padx=20, pady=10)
        footer.pack(fill=tk.X)
        make_button(footer, "Save Settings", self._save_settings, variant="primary", pady=6).pack(side=tk.LEFT, padx=(0, 8))
        make_button(footer, "Reload", self._reload_settings, variant="secondary", pady=6).pack(side=tk.LEFT)
        self.btn_console = make_button(footer, "Show Logs", self._toggle_console, variant="ghost", pady=6)
        self.btn_console.pack(side=tk.RIGHT)
        self.lbl_bench = tk.Label(footer, text="", bg=BG_ROOT, fg=FG_MUTED, font=("Segoe UI", 8))
        self.lbl_bench.pack(side=tk.RIGHT, padx=(0, 12))

        # Collapsible Console Drawer (hidden by default for clean minimal look!)
        self.console_frame = make_card(self.root, padx=10, pady=8)
        self.txt_log = scrolledtext.ScrolledText(
            self.console_frame, height=7, bg=BG_INPUT, fg="#cbd5e1", insertbackground=FG_TEXT,
            relief=tk.FLAT, font=("Consolas", 8), wrap=tk.WORD,
        )
        self.txt_log.pack(fill=tk.BOTH, expand=True)

    def _toggle_console(self) -> None:
        self._console_open = not self._console_open
        if self._console_open:
            self.console_frame.pack(fill=tk.X, padx=20, pady=(0, 12))
            self.btn_console.configure(text="Hide Logs")
        else:
            self.console_frame.pack_forget()
            self.btn_console.configure(text="Show Logs")

    def _update_pin_label(self) -> None:
        if self.app_cfg.pin_protection_enabled:
            self.lbl_pin.configure(text="Helper PIN: Active", fg=SUCCESS)
        else:
            self.lbl_pin.configure(text="Helper PIN: Not Set (Optional)", fg=WARNING)

    def _collect_settings(self) -> GUISettings:
        return GUISettings(
            speed_multiplier=float(self.var_speed.get()),
            sensitivity_x=float(self.var_sens_x.get()),
            sensitivity_y=float(self.var_sens_y.get()),
            estimation_approach=str(self.var_approach.get()),
            invert_x=bool(self.var_invert_x.get()),
            ear_threshold=float(self.var_ear.get()),
            min_blink_duration_ms=float(self.var_blink_ms.get()),
            double_click_window_ms=float(self.var_dbl_ms.get()),
            enable_sound_feedback=bool(self.var_sound.get()),
            enable_head_tilt_scrolling=bool(self.var_tilt_scroll.get()),
            head_tilt_pitch_threshold_deg=float(self.var_tilt_deg.get()),
            scroll_interval_ms=float(self.var_scroll_ms.get()),
            enable_lighting=bool(self.var_lighting.get()),
            enable_clahe=bool(self.var_clahe.get()),
            enable_glare_suppression=bool(self.var_glare.get()),
            target_brightness=float(self.var_brightness.get()),
            enable_recovery=bool(self.var_recovery.get()),
            occlusion_hold_frames=int(self.var_occ_frames.get()),
            max_gaze_jump_px=float(self.var_max_jump.get()),
            enable_profiling=bool(self.var_profiling.get()),
        )

    def _save_settings(self) -> None:
        saved = self.controller.save_settings(self._collect_settings())
        self.app_cfg.auto_start_on_boot = bool(self.var_autostart.get())
        self.app_cfg.require_verification_gate = bool(self.var_gate.get())
        self.app_cfg.verification_required_frames = int(self.var_gate_frames.get())
        self.app_cfg.default_launch_mode = str(self.var_launch_mode.get())
        self.app_cfg.show_debug_overlay = bool(self.var_show_debug.get())
        self.app_cfg.to_yaml()
        self.startup_mgr.set_enabled(self.app_cfg.auto_start_on_boot)
        self._append_log(f"[GUI] Saved {len(saved)} subsystem configs + app_config.yaml.")

    def _reload_settings(self) -> None:
        s = self.controller.load_settings()
        self.app_cfg = AppConfig.from_yaml()
        self.var_speed.set(s.speed_multiplier)
        self.var_sens_x.set(s.sensitivity_x)
        self.var_sens_y.set(s.sensitivity_y)
        self.var_approach.set(s.estimation_approach)
        self.var_invert_x.set(s.invert_x)
        self.var_ear.set(s.ear_threshold)
        self.var_blink_ms.set(s.min_blink_duration_ms)
        self.var_dbl_ms.set(s.double_click_window_ms)
        self.var_sound.set(s.enable_sound_feedback)
        self.var_tilt_scroll.set(s.enable_head_tilt_scrolling)
        self.var_tilt_deg.set(s.head_tilt_pitch_threshold_deg)
        self.var_scroll_ms.set(s.scroll_interval_ms)
        self.var_lighting.set(s.enable_lighting)
        self.var_clahe.set(s.enable_clahe)
        self.var_glare.set(s.enable_glare_suppression)
        self.var_brightness.set(s.target_brightness)
        self.var_recovery.set(s.enable_recovery)
        self.var_occ_frames.set(s.occlusion_hold_frames)
        self.var_max_jump.set(s.max_gaze_jump_px)
        self.var_profiling.set(s.enable_profiling)
        self.var_autostart.set(self.app_cfg.auto_start_on_boot)
        self.var_gate.set(self.app_cfg.require_verification_gate)
        self.var_gate_frames.set(self.app_cfg.verification_required_frames)
        self.var_launch_mode.set(self.app_cfg.default_launch_mode)
        self.var_show_debug.set(self.app_cfg.show_debug_overlay)
        self._update_pin_label()
        self._refresh_identity_status()
        self._refresh_benchmark_summary()

    def _launch(self, subcommand: str, extra_args=None) -> None:
        if self.runner.is_running:
            messagebox.showinfo(
                "Session Active",
                f"'{self.runner.active_command}' is currently using the camera.\nClick 'Stop Session' first.",
                parent=self.root,
            )
            return
        self._save_settings()
        self.runner.start(subcommand, extra_args)

    def _launch_control(self) -> None:
        if self.var_gate.get() and FaceEnrollmentManager().has_enrolled_identity():
            self._launch("gate")
        else:
            self._launch("control-mouse")

    def _launch_enroll(self) -> None:
        if self.runner.is_running:
            messagebox.showinfo("Camera Busy", f"Stop '{self.runner.active_command}' before enrolling.", parent=self.root)
            return
        if not ask_pin_dialog(self.root, self.app_cfg, "Helper PIN to Enroll"):
            return
        name = self.var_enroll_name.get().strip() or "Authorized User"
        agreed = messagebox.askyesno(
            "Biometric Enrollment Consent",
            f"AdaptiveEye will capture local face samples for '{name}' to create a local ArcFace template on this laptop.\n\nEnsure only '{name}' is visible in front of the camera.\n\nDo you consent to proceed?",
            parent=self.root,
        )
        if not agreed:
            return
        self._save_settings()
        if not self._console_open:
            self._toggle_console()
        self.runner.start("enroll", ["--name", name, "--consent-given"])

    def _set_pin(self) -> None:
        if not ask_pin_dialog(self.root, self.app_cfg, "Verify Current PIN"):
            return
        if prompt_set_pin_dialog(self.root, self.app_cfg):
            self.app_cfg.to_yaml()
            self._update_pin_label()

    def _disable_pin(self) -> None:
        if not self.app_cfg.pin_protection_enabled:
            return
        if not ask_pin_dialog(self.root, self.app_cfg, "Verify PIN to Disable"):
            return
        PinManager.clear_pin(self.app_cfg)
        self.app_cfg.to_yaml()
        self._update_pin_label()

    def _delete_identity(self) -> None:
        if not ask_pin_dialog(self.root, self.app_cfg, "Helper PIN to Delete Identity"):
            return
        if not messagebox.askyesno("Delete Identity", "Remove the enrolled biometric profile from this laptop?", parent=self.root):
            return
        FaceEnrollmentManager().delete_enrolled_identity()
        self._refresh_identity_status()

    def _open_wizard(self) -> None:
        if not ask_pin_dialog(self.root, self.app_cfg, "Helper PIN for Setup Wizard"):
            return
        self.runner.stop()
        self.root.destroy()
        from app.launcher.setup_wizard import run_setup_wizard
        run_setup_wizard()

    def _open_developer_dashboard(self) -> None:
        if not ask_pin_dialog(self.root, self.app_cfg, "Developer Dashboard Access"):
            return
        self.runner.stop()
        self.root.destroy()
        from app.gui.developer_dashboard import run_developer_dashboard
        run_developer_dashboard()

    def _stop_active(self) -> None:
        self.runner.stop()

    def _open_reports_folder(self) -> None:
        path = self.controller.experiments_dir.resolve()
        path.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(path))  # type: ignore[attr-defined]
        except Exception as exc:
            self._append_log(f"[GUI] Reports folder: {path} ({exc})")

    def _refresh_identity_status(self) -> None:
        enrolled, label = self.controller.get_identity_status()
        self.lbl_identity.configure(text=label, fg=SUCCESS if enrolled else WARNING)

    def _refresh_benchmark_summary(self) -> None:
        data = self.controller.get_latest_benchmark_summary()
        if not data:
            self.lbl_bench.configure(text="No benchmark yet")
            return
        fps = data.get("avg_fps", 0.0)
        tot = (data.get("total_frame_stats") or {}).get("mean_ms", 0.0)
        mem = data.get("peak_memory_mb", 0.0)
        self.lbl_bench.configure(text=f"{fps:.1f} FPS  •  {tot:.1f} ms  •  {mem:.0f} MB")

    def _append_log(self, line: str) -> None:
        self.txt_log.insert(tk.END, line + "\n")
        self.txt_log.see(tk.END)

    def _poll_logs(self) -> None:
        try:
            while True:
                line = self.log_queue.get_nowait()
                self._append_log(line)
                if "exited (" in line:
                    self._refresh_identity_status()
                    self._refresh_benchmark_summary()
        except queue.Empty:
            pass

        if self.runner.is_running:
            self.lbl_status.configure(text=f"RUNNING: {self.runner.active_command}", fg=ACCENT)
        else:
            self.lbl_status.configure(text="IDLE", fg=SUCCESS)

        self.root.after(150, self._poll_logs)

    def _on_close(self) -> None:
        if self.runner.is_running:
            if not messagebox.askyesno("Quit AdaptiveEye", "Stop the active session and exit?", parent=self.root):
                return
            self.runner.stop()
        self.root.destroy()


def run_gui_control_center() -> None:
    """Launch the redesigned AdaptiveEye Desktop Settings & Control Center."""
    root = tk.Tk()
    AdaptiveEyeControlCenter(root)
    root.mainloop()
