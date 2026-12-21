"""Unit Tests for AdaptiveEye Desktop App Shell, Security PIN, Startup, Auth Gate & Developer Dashboard."""

import json
from pathlib import Path
import tkinter as tk
import pytest

from app.gui.control_center import AdaptiveEyeControlCenter
from app.gui.developer_dashboard import (
    DeveloperDashboardWindow,
    export_viva_summary,
    load_biometric_report,
)
from app.launcher.app_config import AppConfig, PinManager, WindowsStartupManager
from app.launcher.auth_gate import GateStatus, VerificationGateState, VerificationGateWindow
from app.launcher.setup_wizard import SetupWizardWindow


def test_app_config_defaults_and_yaml_roundtrip(tmp_path: Path):
    """AppConfig should default to clean frontend + strict gate and persist cleanly to YAML."""
    cfg = AppConfig()
    assert cfg.require_verification_gate is True
    assert cfg.show_debug_overlay is False
    assert cfg.auto_start_on_boot is False
    assert cfg.pin_protection_enabled is False

    cfg.setup_completed = True
    cfg.auto_start_on_boot = True
    cfg.verification_required_frames = 7
    cfg.default_launch_mode = "control_center"
    cfg_path = tmp_path / "app_config.yaml"
    cfg.to_yaml(cfg_path)

    loaded = AppConfig.from_yaml(cfg_path)
    assert loaded.setup_completed is True
    assert loaded.auto_start_on_boot is True
    assert loaded.verification_required_frames == 7
    assert loaded.default_launch_mode == "control_center"
    assert loaded.show_debug_overlay is False


def test_pin_manager_hash_verify_and_clear():
    """PIN must be validated, hashed with salt (never plaintext), verified, and reset cleanly."""
    cfg = AppConfig()
    # Disabled protection always passes
    assert PinManager.verify_pin(cfg, "anything") is True

    # Invalid PINs rejected
    ok_short, _ = PinManager.set_pin(cfg, "12")
    assert ok_short is False
    ok_alpha, _ = PinManager.set_pin(cfg, "abcd")
    assert ok_alpha is False

    # Valid 4-6 digit PIN succeeds and does not store plaintext
    ok, _ = PinManager.set_pin(cfg, "2580")
    assert ok is True
    assert cfg.pin_protection_enabled is True
    assert "2580" not in cfg.admin_pin_hash
    assert len(cfg.admin_pin_salt) == 32

    assert PinManager.verify_pin(cfg, "2580") is True
    assert PinManager.verify_pin(cfg, "1111") is False

    PinManager.clear_pin(cfg)
    assert cfg.pin_protection_enabled is False
    assert cfg.admin_pin_hash == ""


def test_windows_startup_manager_toggle(tmp_path: Path):
    """Startup manager should create, detect, and remove the VBScript launcher cleanly."""
    startup_dir = tmp_path / "Startup"
    mgr = WindowsStartupManager(startup_dir=startup_dir, project_dir=tmp_path)

    assert mgr.is_enabled() is False
    path = mgr.enable()
    assert path.exists()
    assert mgr.is_enabled() is True
    content = path.read_text(encoding="utf-8")
    assert "main.py" in content and "app" in content

    assert mgr.disable() is True
    assert mgr.is_enabled() is False
    assert mgr.disable() is False


def test_verification_gate_state_machine():
    """Gate must block unknown faces and unlock only after N consecutive authorized frames."""
    gate = VerificationGateState(required_frames=3)

    u0 = gate.update(has_face=False, is_authorized=False, similarity=0.0)
    assert u0.status == GateStatus.WAITING

    u1 = gate.update(has_face=True, is_authorized=True, similarity=0.92)
    assert u1.status == GateStatus.VERIFYING
    assert u1.streak == 1

    # Impostor/mismatch resets streak immediately!
    u_deny = gate.update(has_face=True, is_authorized=False, similarity=0.31)
    assert u_deny.status == GateStatus.DENIED
    assert u_deny.streak == 0

    assert gate.update(has_face=True, is_authorized=True, similarity=0.91).status == GateStatus.VERIFYING
    assert gate.update(has_face=True, is_authorized=True, similarity=0.93).status == GateStatus.VERIFYING
    u_ok = gate.update(has_face=True, is_authorized=True, similarity=0.94)
    assert u_ok.status == GateStatus.UNLOCKED
    assert u_ok.streak == 3


def test_developer_report_loaders_and_viva_export(tmp_path: Path):
    """Biometric loader and combined Viva summary export should produce valid Markdown."""
    exp = tmp_path / "experiments"
    exp.mkdir()
    assert load_biometric_report(exp) is None

    (exp / "biometric_evaluation_report.json").write_text(
        json.dumps({
            "num_genuine_pairs": 100,
            "num_impostor_pairs": 100,
            "genuine_mean_sim": 0.915,
            "impostor_mean_sim": 0.25,
            "eer": 0.0025,
            "eer_threshold": 0.86,
            "recommended_threshold": 0.84,
            "points": [],
        }),
        encoding="utf-8",
    )
    (exp / "performance_benchmark_report.json").write_text(
        json.dumps({
            "avg_fps": 80.5,
            "target_fps": 30.0,
            "budget_compliance_pct": 100.0,
            "peak_memory_mb": 142.0,
            "total_frame_stats": {"mean_ms": 12.4, "p95_ms": 14.1, "max_ms": 15.0},
        }),
        encoding="utf-8",
    )

    bio = load_biometric_report(exp)
    assert bio is not None and bio["eer"] == pytest.approx(0.0025)

    summary_path = export_viva_summary(exp, AppConfig())
    assert summary_path.exists()
    text = summary_path.read_text(encoding="utf-8")
    assert "0.0025" in text
    assert "80.50 FPS" in text


def test_tk_views_smoke_construct_and_destroy(tmp_path: Path):
    """All new minimal Tkinter views should build and destroy cleanly without blocking."""
    for builder in (
        lambda r: AdaptiveEyeControlCenter(r),
        lambda r: DeveloperDashboardWindow(r, experiments_dir=tmp_path),
        lambda r: SetupWizardWindow(r, app_config=AppConfig()),
        lambda r: VerificationGateWindow(r, app_config=AppConfig(), auto_start_camera=False),
    ):
        root = tk.Tk()
        root.withdraw()
        builder(root)
        root.update_idletasks()
        root.destroy()
