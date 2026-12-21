"""AdaptiveEye Desktop Application Launcher Package."""

from app.face_verification.enrollment import FaceEnrollmentManager
from app.launcher.app_config import (
    AppConfig,
    DEFAULT_APP_CONFIG_PATH,
    PinManager,
    WindowsStartupManager,
)
from app.launcher.auth_gate import (
    GateStatus,
    GateUpdate,
    VerificationGateState,
    VerificationGateWindow,
    run_verification_gate,
)
from app.launcher.setup_wizard import SetupWizardWindow, run_setup_wizard


def run_smart_app_launcher() -> None:
    """Route launch cleanly: Setup Wizard -> Verification Gate -> Active Working Stage."""
    cfg = AppConfig.from_yaml()
    has_user = FaceEnrollmentManager().has_enrolled_identity()

    if not cfg.setup_completed or not has_user:
        done = run_setup_wizard()
        if not done:
            return
        cfg = AppConfig.from_yaml()

    mode = cfg.default_launch_mode
    if mode == "developer":
        from app.gui.developer_dashboard import run_developer_dashboard
        run_developer_dashboard()
    elif mode == "control_center":
        from app.gui.control_center import run_gui_control_center
        run_gui_control_center()
    elif cfg.require_verification_gate:
        run_verification_gate()
    else:
        from app.cursor_control.controller import run_os_cursor_control_live
        run_os_cursor_control_live()


__all__ = [
    "AppConfig",
    "DEFAULT_APP_CONFIG_PATH",
    "GateStatus",
    "GateUpdate",
    "PinManager",
    "SetupWizardWindow",
    "VerificationGateState",
    "VerificationGateWindow",
    "WindowsStartupManager",
    "run_setup_wizard",
    "run_smart_app_launcher",
    "run_verification_gate",
]
