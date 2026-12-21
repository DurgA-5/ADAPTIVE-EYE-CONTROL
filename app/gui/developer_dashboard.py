"""AdaptiveEye - Dedicated Developer Analytics & Results Dashboard.

Single clean dashboard for project developers and evaluators displaying:
  - System Overview & Enrolled Identity Metadata
  - Biometric Evaluation (Genuine/Impostor means, EER, FAR/FRR/GAR/F1)
  - Performance Benchmarks (FPS, Mean/P95/Max latency, RAM, embedded PNG chart)
  - Recovery Health, Log Viewer & One-Click Viva Summary Export
"""

import json
import os
from pathlib import Path
import queue
import time
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk
from typing import Any, Dict, Optional

from PIL import Image, ImageTk

from app.face_verification.enrollment import FaceEnrollmentManager
from app.gui.config_store import GUISettingsController, SubsystemProcessRunner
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
    make_button,
    make_card,
)
from app.launcher.app_config import AppConfig, WindowsStartupManager


def load_biometric_report(experiments_dir: Path = Path("experiments")) -> Optional[Dict[str, Any]]:
    """Load biometric_evaluation_report.json if present."""
    path = Path(experiments_dir) / "biometric_evaluation_report.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def export_viva_summary(
    experiments_dir: Path = Path("experiments"),
    app_cfg: Optional[AppConfig] = None,
) -> Path:
    """Export one combined Markdown summary combining biometric + performance results."""
    exp = Path(experiments_dir)
    exp.mkdir(parents=True, exist_ok=True)
    ctrl = GUISettingsController(experiments_dir=exp)
    bio = load_biometric_report(exp)
    perf = ctrl.get_latest_benchmark_summary()
    cfg = app_cfg or AppConfig.from_yaml()
    prof = None
    try:
        prof = FaceEnrollmentManager().get_enrolled_profile()
    except Exception:
        pass

    lines = [
        "# AdaptiveEye — Combined Project Evaluation Summary",
        "",
        f"- **Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Authorized Identity:** {prof.user_name if prof else 'Not Enrolled'}",
        f"- **Auto-Start on Boot:** {'Enabled' if cfg.auto_start_on_boot else 'Disabled'}",
        f"- **Strict Verification Gate:** {'Enabled' if cfg.require_verification_gate else 'Disabled'}",
        f"- **Clean Frontend Overlay:** {'Hidden by default' if not cfg.show_debug_overlay else 'Visible'}",
        "",
        "## Biometric Verification Results",
    ]
    if bio:
        lines.extend([
            f"- **Genuine Pairs:** {bio.get('num_genuine_pairs', 'N/A')} (mean sim: {bio.get('genuine_mean_sim', 0.0):.4f})",
            f"- **Impostor Pairs:** {bio.get('num_impostor_pairs', 'N/A')} (mean sim: {bio.get('impostor_mean_sim', 0.0):.4f})",
            f"- **EER:** {bio.get('eer', 0.0):.4f} at threshold `{bio.get('eer_threshold', 'N/A')}`",
            f"- **Recommended Threshold:** `{bio.get('recommended_threshold', 'N/A')}`",
        ])
    else:
        lines.append("- No biometric evaluation report found yet.")

    lines.extend(["", "## Real-Time Pipeline Performance"])
    if perf:
        tot = perf.get("total_frame_stats") or {}
        lines.extend([
            f"- **Source Report:** `{perf.get('_source_file', 'N/A')}`",
            f"- **Average FPS:** {perf.get('avg_fps', 0.0):.2f} FPS (Target: {perf.get('target_fps', 30.0):.1f} FPS)",
            f"- **Frame Latency:** Mean {tot.get('mean_ms', 0.0):.2f} ms | P95 {tot.get('p95_ms', 0.0):.2f} ms | Max {tot.get('max_ms', 0.0):.2f} ms",
            f"- **Budget Compliance (<= 33.3 ms):** {perf.get('budget_compliance_pct', 0.0):.1f}%",
            f"- **Peak Working-Set Memory:** {perf.get('peak_memory_mb', 0.0):.1f} MB",
        ])
    else:
        lines.append("- No performance benchmark report found yet.")

    out_path = exp / "viva_summary_report.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


class DeveloperDashboardWindow:
    """Clean, minimal dark-themed analytics dashboard for developers and evaluators."""

    def __init__(
        self,
        root: tk.Tk,
        experiments_dir: Optional[Path] = None,
        app_config: Optional[AppConfig] = None,
    ) -> None:
        self.root = root
        self.experiments_dir = Path(experiments_dir or "experiments")
        self.app_cfg = app_config or AppConfig.from_yaml()
        self.ctrl = GUISettingsController(experiments_dir=self.experiments_dir)
        self.log_queue: "queue.Queue[str]" = queue.Queue()
        self.runner = SubsystemProcessRunner(self.log_queue)
        self._chart_photo: Optional[ImageTk.PhotoImage] = None

        self.root.title("AdaptiveEye — Developer Results Dashboard")
        self.root.geometry("960x660")
        self.root.minsize(860, 580)
        self.root.configure(bg=BG_ROOT)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._setup_styles()
        self._build_ui()
        self.refresh_all()
        self._poll_logs()

    def _setup_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Dev.TNotebook", background=BG_ROOT, borderwidth=0)
        style.configure("Dev.TNotebook.Tab", background=BG_CARD, foreground=FG_MUTED, padding=(14, 7), font=("Segoe UI", 9))
        style.map("Dev.TNotebook.Tab", background=[("selected", BG_ELEVATED)], foreground=[("selected", FG_TEXT)])
        style.configure("Dev.Treeview", background=BG_INPUT, foreground=FG_TEXT, fieldbackground=BG_INPUT, borderwidth=0, rowheight=24)
        style.configure("Dev.Treeview.Heading", background=BG_ELEVATED, foreground=FG_MUTED, relief=tk.FLAT, font=("Segoe UI", 8, "bold"))

    def _build_ui(self) -> None:
        # Top bar
        top = tk.Frame(self.root, bg=BG_ROOT, padx=20, pady=14)
        top.pack(fill=tk.X)
        left = tk.Frame(top, bg=BG_ROOT)
        left.pack(side=tk.LEFT)
        tk.Label(left, text="Developer Results Dashboard", bg=BG_ROOT, fg=FG_TEXT, font=("Segoe UI", 15, "bold")).pack(anchor=tk.W)
        tk.Label(left, text="Biometrics • Real-Time Latency • Recovery Health • Reports", bg=BG_ROOT, fg=FG_MUTED, font=("Segoe UI", 8)).pack(anchor=tk.W)

        right = tk.Frame(top, bg=BG_ROOT)
        right.pack(side=tk.RIGHT)
        make_button(right, "Refresh", self.refresh_all, variant="secondary", pady=5).pack(side=tk.LEFT, padx=4)
        make_button(right, "Export Summary", self._export_summary, variant="secondary", pady=5).pack(side=tk.LEFT, padx=4)
        make_button(right, "Open Settings", self._open_settings, variant="primary", pady=5).pack(side=tk.LEFT, padx=(4, 0))

        # Tabs
        self.notebook = ttk.Notebook(self.root, style="Dev.TNotebook")
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 12))

        self.tab_overview = tk.Frame(self.notebook, bg=BG_ROOT, padx=4, pady=12)
        self.tab_bio = tk.Frame(self.notebook, bg=BG_ROOT, padx=4, pady=12)
        self.tab_perf = tk.Frame(self.notebook, bg=BG_ROOT, padx=4, pady=12)
        self.tab_logs = tk.Frame(self.notebook, bg=BG_ROOT, padx=4, pady=12)

        self.notebook.add(self.tab_overview, text="Overview")
        self.notebook.add(self.tab_bio, text="Biometric Evaluation")
        self.notebook.add(self.tab_perf, text="Performance & Charts")
        self.notebook.add(self.tab_logs, text="Logs & Reports")

        self._build_overview_tab()
        self._build_bio_tab()
        self._build_perf_tab()
        self._build_logs_tab()

    def _build_kpi_card(self, parent: tk.Misc, title: str, col: int) -> tk.Label:
        card = make_card(parent, padx=14, pady=12)
        card.grid(row=0, column=col, sticky="nsew", padx=5)
        parent.grid_columnconfigure(col, weight=1)
        tk.Label(card, text=title, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8)).pack(anchor=tk.W)
        val = tk.Label(card, text="—", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 16, "bold"))
        val.pack(anchor=tk.W, pady=(4, 0))
        return val

    def _build_overview_tab(self) -> None:
        kpis = tk.Frame(self.tab_overview, bg=BG_ROOT)
        kpis.pack(fill=tk.X, pady=(0, 12))
        self.kpi_identity = self._build_kpi_card(kpis, "Authorized User", 0)
        self.kpi_eer = self._build_kpi_card(kpis, "Biometric EER", 1)
        self.kpi_fps = self._build_kpi_card(kpis, "Latest Avg FPS", 2)
        self.kpi_ram = self._build_kpi_card(kpis, "Peak Memory", 3)

        details = make_card(self.tab_overview, padx=18, pady=14)
        details.pack(fill=tk.BOTH, expand=True)
        tk.Label(details, text="System & Security Status", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, pady=(0, 8))
        self.txt_overview = tk.Label(details, text="", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9), justify=tk.LEFT, anchor=tk.NW)
        self.txt_overview.pack(fill=tk.X, anchor=tk.W)

        btns = tk.Frame(details, bg=BG_CARD)
        btns.pack(anchor=tk.W, pady=(18, 0))
        make_button(btns, "Run Biometric Eval", lambda: self.runner.start("evaluate-biometrics"), variant="secondary", pady=5).pack(side=tk.LEFT, padx=(0, 8))
        make_button(btns, "Run Pipeline Benchmark", lambda: self.runner.start("benchmark", ["--frames", "60"]), variant="secondary", pady=5).pack(side=tk.LEFT, padx=(0, 8))
        make_button(btns, "Open Reports Folder", self._open_reports_folder, variant="secondary", pady=5).pack(side=tk.LEFT)

    def _build_bio_tab(self) -> None:
        card = make_card(self.tab_bio, padx=16, pady=14)
        card.pack(fill=tk.BOTH, expand=True)
        hdr = tk.Frame(card, bg=BG_CARD)
        hdr.pack(fill=tk.X, pady=(0, 10))
        self.lbl_bio_summary = tk.Label(hdr, text="No biometric report loaded", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 9, "bold"))
        self.lbl_bio_summary.pack(side=tk.LEFT)
        make_button(hdr, "Re-run Evaluation", lambda: self.runner.start("evaluate-biometrics"), variant="secondary", pady=4).pack(side=tk.RIGHT)

        cols = ("threshold", "far", "frr", "gar", "f1")
        self.tree_bio = ttk.Treeview(card, columns=cols, show="headings", style="Dev.Treeview")
        for c, label in zip(cols, ("Threshold", "FAR", "FRR", "GAR", "F1 Score")):
            self.tree_bio.heading(c, text=label)
            self.tree_bio.column(c, width=120, anchor=tk.CENTER)
        self.tree_bio.pack(fill=tk.BOTH, expand=True)

    def _build_perf_tab(self) -> None:
        card = make_card(self.tab_perf, padx=16, pady=12)
        card.pack(fill=tk.BOTH, expand=True)
        hdr = tk.Frame(card, bg=BG_CARD)
        hdr.pack(fill=tk.X, pady=(0, 8))
        self.lbl_perf_summary = tk.Label(hdr, text="No benchmark report loaded", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 9, "bold"))
        self.lbl_perf_summary.pack(side=tk.LEFT)
        make_button(hdr, "Run Benchmark (60f)", lambda: self.runner.start("benchmark", ["--frames", "60"]), variant="secondary", pady=4).pack(side=tk.RIGHT)

        cols = ("stage", "mean", "median", "p95", "max", "share")
        self.tree_perf = ttk.Treeview(card, columns=cols, show="headings", height=7, style="Dev.Treeview")
        for c, label in zip(cols, ("Stage", "Mean (ms)", "Median (ms)", "P95 (ms)", "Max (ms)", "Share %")):
            self.tree_perf.heading(c, text=label)
            self.tree_perf.column(c, width=110, anchor=tk.CENTER)
        self.tree_perf.pack(fill=tk.X, pady=(0, 10))

        self.lbl_chart = tk.Label(card, text="Chart PNG will appear here after running benchmark.", bg=BG_INPUT, fg=FG_MUTED, font=("Segoe UI", 9))
        self.lbl_chart.pack(fill=tk.BOTH, expand=True)

    def _build_logs_tab(self) -> None:
        card = make_card(self.tab_logs, padx=14, pady=12)
        card.pack(fill=tk.BOTH, expand=True)
        hdr = tk.Frame(card, bg=BG_CARD)
        hdr.pack(fill=tk.X, pady=(0, 6))
        tk.Label(hdr, text="Evaluation Task Output & Recent Logs", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        make_button(hdr, "Open Reports Folder", self._open_reports_folder, variant="secondary", pady=4).pack(side=tk.RIGHT)

        self.txt_logs = scrolledtext.ScrolledText(
            card, bg=BG_INPUT, fg="#cbd5e1", insertbackground=FG_TEXT,
            relief=tk.FLAT, font=("Consolas", 9), wrap=tk.WORD,
        )
        self.txt_logs.pack(fill=tk.BOTH, expand=True)

    def refresh_all(self) -> None:
        """Reload identity, biometric, benchmark, and chart data from disk."""
        self.app_cfg = AppConfig.from_yaml()
        bio = load_biometric_report(self.experiments_dir)
        perf = self.ctrl.get_latest_benchmark_summary()
        prof = None
        try:
            prof = FaceEnrollmentManager().get_enrolled_profile()
        except Exception:
            pass

        self.kpi_identity.configure(text=prof.user_name if prof else "None", fg=SUCCESS if prof else WARNING)
        self.kpi_eer.configure(text=f"{bio['eer']:.4f}" if bio and "eer" in bio else "—", fg=ACCENT)
        self.kpi_fps.configure(text=f"{perf['avg_fps']:.1f}" if perf and "avg_fps" in perf else "—", fg=SUCCESS)
        self.kpi_ram.configure(text=f"{perf['peak_memory_mb']:.0f} MB" if perf and "peak_memory_mb" in perf else "—", fg=FG_TEXT)

        startup_on = WindowsStartupManager().is_enabled()
        overview_lines = [
            f"Enrolled Profile:      {prof.user_name + ' (' + str(prof.num_samples) + ' samples)' if prof else 'Not enrolled'}",
            f"Windows Auto-Start:    {'Enabled' if startup_on else 'Disabled'}",
            f"Verification Gate:     {'Strict (Locked until verified)' if self.app_cfg.require_verification_gate else 'Disabled'}",
            f"Helper PIN Protection: {'Enabled' if self.app_cfg.pin_protection_enabled else 'Disabled'}",
            f"Frontend Overlay:      {'Hidden (Clean User View)' if not self.app_cfg.show_debug_overlay else 'Visible (Debug View)'}",
        ]
        if perf:
            overview_lines.append(f"Latest Benchmark File: {perf.get('_source_file', 'N/A')}  |  Compliance: {perf.get('budget_compliance_pct', 0.0):.1f}%")
        self.txt_overview.configure(text="\n".join(overview_lines))

        # Populate biometric table
        for item in self.tree_bio.get_children():
            self.tree_bio.delete(item)
        if bio:
            self.lbl_bio_summary.configure(
                text=f"Genuine μ={bio.get('genuine_mean_sim', 0):.3f} | Impostor μ={bio.get('impostor_mean_sim', 0):.3f} | EER={bio.get('eer', 0):.4f} | Rec. Thr={bio.get('recommended_threshold', 0):.2f}"
            )
            pts = bio.get("points", [])
            for pt in pts:
                if abs((pt.get("threshold", 0) * 100) % 5) < 0.1 or pt.get("threshold") in (bio.get("eer_threshold"), bio.get("recommended_threshold")):
                    self.tree_bio.insert(
                        "", tk.END,
                        values=(
                            f"{pt.get('threshold', 0):.2f}",
                            f"{pt.get('far', 0):.4f}",
                            f"{pt.get('frr', 0):.4f}",
                            f"{pt.get('gar', 0):.4f}",
                            f"{pt.get('f1_score', 0):.4f}",
                        ),
                    )

        # Populate perf table & chart
        for item in self.tree_perf.get_children():
            self.tree_perf.delete(item)
        if perf:
            tot = perf.get("total_frame_stats") or {}
            self.lbl_perf_summary.configure(
                text=f"{perf.get('_source_file', '')}  |  Avg {perf.get('avg_fps', 0):.1f} FPS  |  Total {tot.get('mean_ms', 0):.2f} ms (P95 {tot.get('p95_ms', 0):.2f} ms)  |  RAM {perf.get('peak_memory_mb', 0):.1f} MB"
            )
            for s in perf.get("stages", []):
                self.tree_perf.insert(
                    "", tk.END,
                    values=(s["stage"], f"{s['mean_ms']:.2f}", f"{s['median_ms']:.2f}", f"{s['p95_ms']:.2f}", f"{s['max_ms']:.2f}", f"{s['share_pct']:.1f}%"),
                )
            if tot:
                self.tree_perf.insert(
                    "", tk.END,
                    values=(tot["stage"], f"{tot['mean_ms']:.2f}", f"{tot['median_ms']:.2f}", f"{tot['p95_ms']:.2f}", f"{tot['max_ms']:.2f}", "100.0%"),
                )

        chart_path = self.experiments_dir / "performance_benchmark_chart.png"
        if chart_path.exists():
            try:
                img = Image.open(chart_path)
                img.thumbnail((840, 290))
                self._chart_photo = ImageTk.PhotoImage(img)
                self.lbl_chart.configure(image=self._chart_photo, text="")
            except Exception:
                self.lbl_chart.configure(text=f"Chart saved at {chart_path}")

    def _export_summary(self) -> None:
        out = export_viva_summary(self.experiments_dir, self.app_cfg)
        self.txt_logs.insert(tk.END, f"[DEV] Exported combined summary: {out}\n")
        self.txt_logs.see(tk.END)
        messagebox.showinfo("Summary Exported", f"Combined report saved to:\n{out}", parent=self.root)

    def _open_reports_folder(self) -> None:
        path = self.experiments_dir.resolve()
        path.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(path))  # type: ignore[attr-defined]
        except Exception:
            pass

    def _open_settings(self) -> None:
        self.runner.stop()
        self.root.destroy()
        from app.gui.control_center import run_gui_control_center
        run_gui_control_center()

    def _poll_logs(self) -> None:
        try:
            while True:
                line = self.log_queue.get_nowait()
                self.txt_logs.insert(tk.END, line + "\n")
                self.txt_logs.see(tk.END)
                if "exited (" in line:
                    self.refresh_all()
        except queue.Empty:
            pass
        self.root.after(150, self._poll_logs)

    def _on_close(self) -> None:
        self.runner.stop()
        self.root.destroy()


def run_developer_dashboard() -> None:
    """Launch the dedicated AdaptiveEye Developer Analytics & Results Dashboard."""
    root = tk.Tk()
    DeveloperDashboardWindow(root)
    root.mainloop()
