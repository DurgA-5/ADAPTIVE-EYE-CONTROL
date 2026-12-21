"""Module 17 Desktop GUI Control Center Unit Tests (Headless-Safe)."""

import json
from pathlib import Path
import queue
from unittest.mock import MagicMock
import pytest

from app.gui.config_store import (
    GUISettings,
    GUISettingsController,
    SubsystemProcessRunner,
)


def test_gui_settings_save_and_reload_roundtrip(tmp_path: Path):
    """Saving GUISettings should persist to all subsystem YAML files and preserve extra keys."""
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    # Seed one YAML with an unrelated field to verify preservation
    (cfg_dir / "cursor_control_config.yaml").write_text(
        "cursor_control:\n  mouse_backend: win32\n  speed_multiplier: 0.65\n",
        encoding="utf-8",
    )

    ctrl = GUISettingsController(config_dir=cfg_dir, experiments_dir=tmp_path / "exp")
    custom = GUISettings(
        speed_multiplier=0.80,
        sensitivity_x=1.60,
        sensitivity_y=1.40,
        estimation_approach="pure_iris",
        invert_x=False,
        ear_threshold=0.205,
        min_blink_duration_ms=210.0,
        double_click_window_ms=650.0,
        enable_sound_feedback=False,
        enable_head_tilt_scrolling=False,
        head_tilt_pitch_threshold_deg=10.5,
        scroll_interval_ms=75.0,
        enable_lighting=False,
        enable_clahe=False,
        enable_glare_suppression=True,
        target_brightness=132.0,
        enable_recovery=True,
        occlusion_hold_frames=9,
        max_gaze_jump_px=550.0,
        enable_profiling=False,
    )

    saved = ctrl.save_settings(custom)
    assert len(saved) == 7

    # Untouched field must survive
    assert "mouse_backend: win32" in (cfg_dir / "cursor_control_config.yaml").read_text(encoding="utf-8")

    reloaded = ctrl.load_settings()
    assert reloaded.speed_multiplier == pytest.approx(0.80)
    assert reloaded.estimation_approach == "pure_iris"
    assert reloaded.invert_x is False
    assert reloaded.ear_threshold == pytest.approx(0.205)
    assert reloaded.enable_head_tilt_scrolling is False
    assert reloaded.enable_lighting is False
    assert reloaded.target_brightness == pytest.approx(132.0)
    assert reloaded.occlusion_hold_frames == 9
    assert reloaded.enable_profiling is False


def test_gui_benchmark_summary_reader(tmp_path: Path):
    """Controller should load the newest benchmark JSON report if present."""
    exp_dir = tmp_path / "experiments"
    exp_dir.mkdir()
    ctrl = GUISettingsController(config_dir=tmp_path / "cfg", experiments_dir=exp_dir)
    assert ctrl.get_latest_benchmark_summary() is None

    rep_file = exp_dir / "performance_benchmark_report.json"
    rep_file.write_text(json.dumps({"avg_fps": 72.5, "peak_memory_mb": 140.0}), encoding="utf-8")
    summary = ctrl.get_latest_benchmark_summary()
    assert summary is not None
    assert summary["avg_fps"] == pytest.approx(72.5)
    assert summary["_source_file"] == "performance_benchmark_report.json"


def test_process_runner_build_start_and_stop():
    """SubsystemProcessRunner should build commands, launch once, and terminate cleanly."""
    log_q: "queue.Queue[str]" = queue.Queue()
    mock_proc = MagicMock()
    mock_proc.poll.side_effect = [None, None, None, 0]
    mock_proc.stdout = iter(["hello from eye control\n"])

    mock_popen = MagicMock(return_value=mock_proc)
    runner = SubsystemProcessRunner(
        log_queue=log_q,
        python_executable="python",
        script_path="main.py",
        popen_fn=mock_popen,
    )

    cmd = runner.build_command("enroll", ["--name", "Durga"])
    assert cmd == ["python", "-u", "main.py", "enroll", "--name", "Durga"]

    assert runner.start("control-mouse") is True
    assert runner.active_command == "control-mouse"
    assert mock_popen.call_count == 1

    # Duplicate launch rejected while active
    assert runner.start("verify") is False

    assert runner.stop() is True
    assert mock_proc.terminate.call_count == 1
    assert runner.active_command is None
