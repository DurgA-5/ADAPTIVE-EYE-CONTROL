"""Module 15 Fail-Safe Recovery & Self-Healing Pipeline Unit Tests."""

from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
import pytest

from app.core.datatypes import Point2D
from app.recovery.manager import (
    CameraWatchdog,
    RecoveryConfig,
    RecoveryManager,
    SystemHealthState,
)


def test_recovery_config_defaults():
    """Verify default RecoveryConfig values."""
    cfg = RecoveryConfig()
    assert cfg.enable_recovery is True
    assert cfg.max_consecutive_frame_drops >= 1
    assert cfg.max_reconnect_attempts >= 1
    assert cfg.occlusion_hold_frames >= 1
    assert cfg.recovery_warmup_frames >= 1
    assert cfg.max_gaze_jump_px > 0


def test_recovery_config_from_yaml(tmp_path: Path):
    """Verify loading RecoveryConfig from YAML."""
    yaml_content = """
recovery:
  enable_recovery: true
  max_consecutive_frame_drops: 3
  max_reconnect_attempts: 4
  reconnect_base_delay_s: 0.25
  reconnect_max_delay_s: 2.0
  occlusion_hold_frames: 4
  recovery_warmup_frames: 3
  max_gaze_jump_px: 500.0
  max_anomaly_streak: 2
"""
    cfg_file = tmp_path / "custom_recovery.yaml"
    cfg_file.write_text(yaml_content, encoding="utf-8")

    cfg = RecoveryConfig.from_yaml(cfg_file)
    assert cfg.max_consecutive_frame_drops == 3
    assert cfg.max_reconnect_attempts == 4
    assert cfg.reconnect_base_delay_s == 0.25
    assert cfg.reconnect_max_delay_s == 2.0
    assert cfg.occlusion_hold_frames == 4
    assert cfg.recovery_warmup_frames == 3
    assert cfg.max_gaze_jump_px == 500.0
    assert cfg.max_anomaly_streak == 2


def test_recovery_config_missing_yaml_falls_back(tmp_path: Path):
    """Missing YAML file should safely return default configuration."""
    cfg = RecoveryConfig.from_yaml(tmp_path / "nonexistent.yaml")
    assert cfg.enable_recovery is True
    assert cfg.occlusion_hold_frames == 6


def test_healthy_frame_passthrough():
    """Valid eyes and smooth gaze should remain HEALTHY and pass coordinates through."""
    mgr = RecoveryManager()
    d = mgr.evaluate_frame(gaze_x=800, gaze_y=450, is_gaze_valid=True, has_eyes=True)
    assert d.health_state == SystemHealthState.HEALTHY
    assert d.is_safe_to_move is True
    assert d.safe_x == 800
    assert d.safe_y == 450
    assert d.is_anomaly_rejected is False
    assert d.should_reset_stabilizer is False


def test_landmark_validation():
    """Validate finite bounded landmarks and reject NaN/Inf/out-of-range values."""
    mgr = RecoveryManager()
    assert mgr.validate_landmarks(None) is True
    assert mgr.validate_landmarks([Point2D(0.5, 0.5), Point2D(0.2, 0.8)]) is True
    assert mgr.validate_landmarks([Point2D(float("nan"), 0.5)]) is False
    assert mgr.validate_landmarks([Point2D(0.5, float("inf"))]) is False
    assert mgr.validate_landmarks([Point2D(2.5, 0.5)]) is False
    assert mgr.validate_landmarks([Point2D(-1.0, 0.5)]) is False


def test_corrupted_landmark_frame_holds_cursor():
    """Corrupted landmarks should be rejected and hold the last safe position."""
    mgr = RecoveryManager(RecoveryConfig(occlusion_hold_frames=3))
    mgr.evaluate_frame(600, 400, is_gaze_valid=True, has_eyes=True)

    d = mgr.evaluate_frame(
        gaze_x=1500,
        gaze_y=900,
        is_gaze_valid=True,
        has_eyes=True,
        landmarks=[Point2D(float("nan"), 0.5)],
    )
    assert d.is_anomaly_rejected is True
    assert d.is_safe_to_move is False
    assert d.safe_x == 600
    assert d.safe_y == 400
    assert mgr.total_landmark_failures == 1


def test_occlusion_hold_and_warmup_recovery():
    """Lost eyes should enter OCCLUDED, hold cursor, warm up on return, then reset stabilizer."""
    cfg = RecoveryConfig(occlusion_hold_frames=3, recovery_warmup_frames=3, auto_reset_stabilizer_on_recovery=True)
    mgr = RecoveryManager(cfg)

    # Establish safe anchor
    mgr.evaluate_frame(500, 300, is_gaze_valid=True, has_eyes=True)

    # Lose eyes for 3 frames -> OCCLUDED
    for _ in range(2):
        d = mgr.evaluate_frame(0, 0, is_gaze_valid=False, has_eyes=False)
        assert d.health_state == SystemHealthState.DEGRADED
        assert d.safe_x == 500
        assert d.safe_y == 300

    d_occ = mgr.evaluate_frame(0, 0, is_gaze_valid=False, has_eyes=False)
    assert d_occ.health_state == SystemHealthState.OCCLUDED
    assert d_occ.is_safe_to_move is False
    assert mgr.total_occlusion_events == 1

    # Eyes return -> RECOVERING warmup for 2 frames before re-engaging on 3rd
    d_w1 = mgr.evaluate_frame(900, 600, is_gaze_valid=True, has_eyes=True)
    assert d_w1.health_state == SystemHealthState.RECOVERING
    assert d_w1.is_safe_to_move is False
    assert d_w1.safe_x == 500  # Still holding safely

    d_w2 = mgr.evaluate_frame(905, 605, is_gaze_valid=True, has_eyes=True)
    assert d_w2.health_state == SystemHealthState.RECOVERING
    assert d_w2.is_safe_to_move is False

    d_rec = mgr.evaluate_frame(910, 610, is_gaze_valid=True, has_eyes=True)
    assert d_rec.health_state == SystemHealthState.HEALTHY
    assert d_rec.is_safe_to_move is True
    assert d_rec.should_reset_stabilizer is True
    assert d_rec.safe_x == 910
    assert d_rec.safe_y == 610
    assert mgr.total_recoveries == 1


def test_gaze_spike_filter_and_sustained_saccade_acceptance():
    """Single-frame spike should be rejected; sustained saccade should be accepted."""
    cfg = RecoveryConfig(max_gaze_jump_px=500.0, max_anomaly_streak=3)
    mgr = RecoveryManager(cfg)

    mgr.evaluate_frame(400, 400, is_gaze_valid=True, has_eyes=True)

    # 1st spike -> rejected
    d1 = mgr.evaluate_frame(1600, 900, is_gaze_valid=True, has_eyes=True)
    assert d1.is_anomaly_rejected is True
    assert d1.is_safe_to_move is False
    assert d1.safe_x == 400
    assert d1.safe_y == 400

    # 2nd consecutive frame -> still rejected
    d2 = mgr.evaluate_frame(1605, 905, is_gaze_valid=True, has_eyes=True)
    assert d2.is_anomaly_rejected is True

    # 3rd consecutive frame -> confirmed real saccade, accepted cleanly!
    d3 = mgr.evaluate_frame(1610, 910, is_gaze_valid=True, has_eyes=True)
    assert d3.is_anomaly_rejected is False
    assert d3.is_safe_to_move is True
    assert d3.health_state == SystemHealthState.HEALTHY
    assert d3.safe_x == 1610
    assert d3.safe_y == 910


def test_camera_watchdog_reconnects_after_drops():
    """Watchdog should auto-reconnect after consecutive frame drops and resume streaming."""
    slept: list[float] = []
    cfg = RecoveryConfig(
        max_consecutive_frame_drops=2,
        max_reconnect_attempts=3,
        reconnect_base_delay_s=0.1,
        reconnect_max_delay_s=0.4,
    )
    watchdog = CameraWatchdog(cfg, sleep_fn=slept.append)

    good_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    cam = MagicMock()
    cam.is_opened = True
    # Two drops trigger reconnect, then next read succeeds
    cam.read_frame.side_effect = [(False, None), (False, None), (True, good_frame)]

    ok1, f1, rec1 = watchdog.read_frame_safe(cam)
    assert ok1 is False and f1 is None and rec1 is False
    assert watchdog.state == SystemHealthState.DEGRADED

    ok2, f2, rec2 = watchdog.read_frame_safe(cam)
    assert ok2 is True and f2 is good_frame and rec2 is True
    assert watchdog.state == SystemHealthState.HEALTHY
    assert watchdog.total_reconnects == 1
    assert cam.stop.call_count == 1
    assert cam.start.call_count == 1
    assert slept == [0.1]


def test_camera_watchdog_fails_after_max_attempts():
    """Watchdog should enter FAILED state when reconnect attempts are exhausted."""
    slept: list[float] = []
    cfg = RecoveryConfig(
        max_consecutive_frame_drops=1,
        max_reconnect_attempts=3,
        reconnect_base_delay_s=0.1,
        reconnect_max_delay_s=0.25,
    )
    watchdog = CameraWatchdog(cfg, sleep_fn=slept.append)

    cam = MagicMock()
    cam.is_opened = False
    cam.start.side_effect = RuntimeError("Device unplugged")

    ok, frame, rec = watchdog.read_frame_safe(cam)
    assert ok is False and frame is None and rec is False
    assert watchdog.state == SystemHealthState.FAILED
    # Backoff capped at 0.25: 0.1, 0.2, 0.25
    assert slept == pytest.approx([0.1, 0.2, 0.25])


def test_summary_and_hud_rendering():
    """Verify summary payload and HUD badge rendering."""
    mgr = RecoveryManager(RecoveryConfig(occlusion_hold_frames=2, recovery_warmup_frames=1))
    d = mgr.evaluate_frame(500, 300, is_gaze_valid=True, has_eyes=True)
    summary = mgr.get_summary()
    assert summary["health_state"] == "HEALTHY"
    assert "total_recoveries" in summary
    assert "total_anomalies_rejected" in summary

    canvas = np.zeros((240, 320, 3), dtype=np.uint8)
    out = mgr.draw_recovery_hud(canvas, d)
    assert out.shape == canvas.shape
    assert np.any(out > 0)


def test_disabled_recovery_passthrough():
    """Disabled recovery should pass frames straight through."""
    mgr = RecoveryManager(RecoveryConfig(enable_recovery=False))
    d = mgr.evaluate_frame(200, 300, is_gaze_valid=True, has_eyes=False)
    assert d.health_state == SystemHealthState.HEALTHY
    assert d.is_safe_to_move is True
    assert d.safe_x == 200
    assert d.safe_y == 300
