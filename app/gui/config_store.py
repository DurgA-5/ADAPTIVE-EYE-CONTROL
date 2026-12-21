"""AdaptiveEye - Module 17: GUI Settings Store & Process Coordinator.

Headless-safe backend controller that reads/writes subsystem YAML configurations,
queries enrolled biometric identity & latest benchmark telemetry, and builds/manages
CLI child processes for the Desktop GUI Control Center.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

from app.core.logger import get_logger
from app.face_verification.enrollment import FaceEnrollmentManager

logger = get_logger("GUIControlCenter")


def _read_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _write_yaml(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=False)


@dataclass
class GUISettings:
    """Editable subset of AdaptiveEye configuration exposed in the Control Center."""

    # Cursor & Gaze
    speed_multiplier: float = 0.65
    sensitivity_x: float = 1.45
    sensitivity_y: float = 1.30
    estimation_approach: str = "compound"
    invert_x: bool = False

    # Blink & Scroll
    ear_threshold: float = 0.195
    min_blink_duration_ms: float = 180.0
    double_click_window_ms: float = 700.0
    enable_sound_feedback: bool = True
    enable_head_tilt_scrolling: bool = True
    head_tilt_pitch_threshold_deg: float = 8.5
    scroll_interval_ms: float = 60.0

    # Lighting, Recovery & Telemetry
    enable_lighting: bool = True
    enable_clahe: bool = True
    enable_glare_suppression: bool = True
    target_brightness: float = 118.0
    enable_recovery: bool = True
    occlusion_hold_frames: int = 6
    max_gaze_jump_px: float = 650.0
    enable_profiling: bool = True


class GUISettingsController:
    """Loads, validates, and persists settings across AdaptiveEye YAML config files."""

    def __init__(self, config_dir: Optional[Path] = None, experiments_dir: Optional[Path] = None) -> None:
        self.config_dir = Path(config_dir or "config")
        self.experiments_dir = Path(experiments_dir or "experiments")

    def load_settings(self) -> GUISettings:
        """Read current values from all subsystem YAML files into a GUISettings instance."""
        cursor = _read_yaml(self.config_dir / "cursor_control_config.yaml").get("cursor_control", {})
        gaze = _read_yaml(self.config_dir / "gaze_estimation_config.yaml").get("gaze_estimation", {})
        blink = _read_yaml(self.config_dir / "blink_detection_config.yaml").get("blink_detection", {})
        scroll = _read_yaml(self.config_dir / "scrolling_config.yaml").get("scrolling", {})
        light = _read_yaml(self.config_dir / "lighting_config.yaml").get("lighting", {})
        rec = _read_yaml(self.config_dir / "recovery_config.yaml").get("recovery", {})
        tel = _read_yaml(self.config_dir / "telemetry_config.yaml").get("telemetry", {})

        return GUISettings(
            speed_multiplier=float(cursor.get("speed_multiplier", 0.65)),
            sensitivity_x=float(gaze.get("sensitivity_x", 1.45)),
            sensitivity_y=float(gaze.get("sensitivity_y", 1.30)),
            estimation_approach=str(gaze.get("estimation_approach", "compound")),
            invert_x=bool(gaze.get("invert_x", False)),
            ear_threshold=float(blink.get("ear_threshold", 0.195)),
            min_blink_duration_ms=float(blink.get("min_blink_duration_ms", 180.0)),
            double_click_window_ms=float(blink.get("double_click_window_ms", 700.0)),
            enable_sound_feedback=bool(blink.get("enable_sound_feedback", True)),
            enable_head_tilt_scrolling=bool(scroll.get("enable_head_tilt_scrolling", True)),
            head_tilt_pitch_threshold_deg=float(scroll.get("head_tilt_pitch_threshold_deg", 8.5)),
            scroll_interval_ms=float(scroll.get("scroll_interval_ms", 60.0)),
            enable_lighting=bool(light.get("enable_enhancement", True)),
            enable_clahe=bool(light.get("enable_clahe", True)),
            enable_glare_suppression=bool(light.get("enable_glare_suppression", True)),
            target_brightness=float(light.get("target_brightness", 118.0)),
            enable_recovery=bool(rec.get("enable_recovery", True)),
            occlusion_hold_frames=int(rec.get("occlusion_hold_frames", 6)),
            max_gaze_jump_px=float(rec.get("max_gaze_jump_px", 650.0)),
            enable_profiling=bool(tel.get("enable_profiling", True)),
        )

    def save_settings(self, settings: GUISettings) -> List[Path]:
        """Persist GUISettings back into each YAML config while preserving untouched keys."""
        saved: List[Path] = []

        def _update(filename: str, section: str, updates: Dict[str, Any]) -> None:
            path = self.config_dir / filename
            data = _read_yaml(path)
            sec = data.setdefault(section, {})
            sec.update(updates)
            _write_yaml(path, data)
            saved.append(path)

        _update("cursor_control_config.yaml", "cursor_control", {
            "speed_multiplier": round(float(settings.speed_multiplier), 2),
        })
        _update("gaze_estimation_config.yaml", "gaze_estimation", {
            "sensitivity_x": round(float(settings.sensitivity_x), 2),
            "sensitivity_y": round(float(settings.sensitivity_y), 2),
            "estimation_approach": str(settings.estimation_approach),
            "invert_x": bool(settings.invert_x),
        })
        _update("blink_detection_config.yaml", "blink_detection", {
            "ear_threshold": round(float(settings.ear_threshold), 3),
            "min_blink_duration_ms": round(float(settings.min_blink_duration_ms), 1),
            "double_click_window_ms": round(float(settings.double_click_window_ms), 1),
            "enable_sound_feedback": bool(settings.enable_sound_feedback),
        })
        _update("scrolling_config.yaml", "scrolling", {
            "enable_head_tilt_scrolling": bool(settings.enable_head_tilt_scrolling),
            "head_tilt_pitch_threshold_deg": round(float(settings.head_tilt_pitch_threshold_deg), 1),
            "scroll_interval_ms": round(float(settings.scroll_interval_ms), 1),
        })
        _update("lighting_config.yaml", "lighting", {
            "enable_enhancement": bool(settings.enable_lighting),
            "enable_clahe": bool(settings.enable_clahe),
            "enable_glare_suppression": bool(settings.enable_glare_suppression),
            "target_brightness": round(float(settings.target_brightness), 1),
        })
        _update("recovery_config.yaml", "recovery", {
            "enable_recovery": bool(settings.enable_recovery),
            "occlusion_hold_frames": int(settings.occlusion_hold_frames),
            "max_gaze_jump_px": round(float(settings.max_gaze_jump_px), 1),
        })
        _update("telemetry_config.yaml", "telemetry", {
            "enable_profiling": bool(settings.enable_profiling),
        })

        logger.info("Saved GUI settings to %d YAML configuration files.", len(saved))
        return saved

    @staticmethod
    def get_identity_status() -> Tuple[bool, str]:
        """Return (is_enrolled, display_label) from FaceEnrollmentManager."""
        try:
            mgr = FaceEnrollmentManager()
            profile = mgr.get_enrolled_profile()
            if profile is not None:
                return True, f"Enrolled: {profile.user_name}"
        except Exception as exc:
            logger.debug("Could not read biometric enrollment status: %s", exc)
        return False, "Not Enrolled"

    def get_latest_benchmark_summary(self) -> Optional[Dict[str, Any]]:
        """Load the most recent benchmark JSON report if available."""
        candidates = [
            self.experiments_dir / "live_session_benchmark.json",
            self.experiments_dir / "performance_benchmark_report.json",
        ]
        existing = [p for p in candidates if p.exists()]
        if not existing:
            return None
        latest = max(existing, key=lambda p: p.stat().st_mtime)
        try:
            data = json.loads(latest.read_text(encoding="utf-8"))
            data["_source_file"] = latest.name
            return data
        except Exception as exc:
            logger.debug("Failed to parse benchmark file %s: %s", latest, exc)
            return None


class SubsystemProcessRunner:
    """Safely spawns and terminates AdaptiveEye CLI subcommands with live log capture."""

    def __init__(
        self,
        log_queue: "queue.Queue[str]",
        python_executable: Optional[str] = None,
        script_path: Optional[str] = None,
        popen_fn: Callable[..., Any] = subprocess.Popen,
    ) -> None:
        self.log_queue = log_queue
        self.python_executable = python_executable or sys.executable
        self.script_path = script_path or "main.py"
        self._popen = popen_fn
        self._process: Optional[subprocess.Popen] = None
        self._reader_thread: Optional[threading.Thread] = None
        self.active_command: Optional[str] = None

    def build_command(self, subcommand: str, extra_args: Optional[List[str]] = None) -> List[str]:
        """Construct the command list for launching a subsystem (handles frozen PyInstaller .exe too)."""
        if getattr(sys, "frozen", False):
            cmd = [self.python_executable, subcommand]
        else:
            cmd = [self.python_executable, "-u", self.script_path, subcommand]
        if extra_args:
            cmd.extend(extra_args)
        return cmd

    @property
    def is_running(self) -> bool:
        """Return True if a child subsystem process is currently running."""
        return self._process is not None and self._process.poll() is None

    def start(self, subcommand: str, extra_args: Optional[List[str]] = None) -> bool:
        """Launch a subcommand if none is currently active."""
        if self.is_running:
            self.log_queue.put(f"[GUI] Stop '{self.active_command}' before starting '{subcommand}'.")
            return False

        cmd = self.build_command(subcommand, extra_args)
        self.log_queue.put(f"[GUI] Launching: {' '.join(cmd)}")
        try:
            proc = self._popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            self._process = proc
            self.active_command = subcommand

            def _pump_output() -> None:
                try:
                    if proc.stdout is not None:
                        for line in proc.stdout:
                            self.log_queue.put(line.rstrip("\r\n"))
                except Exception as exc:
                    self.log_queue.put(f"[GUI] Log reader ended: {exc}")
                finally:
                    rc = proc.poll()
                    self.log_queue.put(f"[GUI] '{subcommand}' exited (code={rc}).")

            self._reader_thread = threading.Thread(target=_pump_output, daemon=True)
            self._reader_thread.start()
            return True
        except Exception as exc:
            self.log_queue.put(f"[GUI] Failed to launch '{subcommand}': {exc}")
            self._process = None
            self.active_command = None
            return False

    def stop(self) -> bool:
        """Gracefully stop the running child process if any."""
        if self._process is None or not self.is_running:
            self._process = None
            self.active_command = None
            return False

        cmd_name = self.active_command or "process"
        self.log_queue.put(f"[GUI] Stopping '{cmd_name}'...")
        try:
            self._process.terminate()
            self._process.wait(timeout=3.0)
        except Exception:
            try:
                self._process.kill()
            except Exception:
                pass
        finally:
            self._process = None
            self.active_command = None
        return True
