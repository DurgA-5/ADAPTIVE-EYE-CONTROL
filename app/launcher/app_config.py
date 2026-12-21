"""AdaptiveEye - App Configuration, Helper PIN Security & Windows Startup Manager."""

from dataclasses import dataclass
import hashlib
import hmac
import os
from pathlib import Path
import secrets
import sys
from typing import Optional, Tuple

import yaml

from app.core.logger import get_logger

logger = get_logger("AppConfig")

DEFAULT_APP_CONFIG_PATH = Path("config/app_config.yaml")
PIN_HASH_ITERATIONS = 120_000


@dataclass
class AppConfig:
    """Application-level lifecycle, security, startup, and UI display preferences."""

    setup_completed: bool = False
    auto_start_on_boot: bool = False
    require_verification_gate: bool = True
    verification_required_frames: int = 5
    verification_timeout_s: int = 0
    default_launch_mode: str = "gate"
    show_debug_overlay: bool = False
    hide_camera_in_user_mode: bool = False
    pin_protection_enabled: bool = False
    admin_pin_salt: str = ""
    admin_pin_hash: str = ""

    @classmethod
    def from_yaml(cls, yaml_path: Path = DEFAULT_APP_CONFIG_PATH) -> "AppConfig":
        """Load AppConfig from YAML with safe defaults."""
        if not yaml_path.exists():
            return cls()
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        a_data = data.get("app", {})
        return cls(
            setup_completed=bool(a_data.get("setup_completed", False)),
            auto_start_on_boot=bool(a_data.get("auto_start_on_boot", False)),
            require_verification_gate=bool(a_data.get("require_verification_gate", True)),
            verification_required_frames=max(1, int(a_data.get("verification_required_frames", 5))),
            verification_timeout_s=max(0, int(a_data.get("verification_timeout_s", 0))),
            default_launch_mode=str(a_data.get("default_launch_mode", "gate")),
            show_debug_overlay=bool(a_data.get("show_debug_overlay", False)),
            hide_camera_in_user_mode=bool(a_data.get("hide_camera_in_user_mode", False)),
            pin_protection_enabled=bool(a_data.get("pin_protection_enabled", False)),
            admin_pin_salt=str(a_data.get("admin_pin_salt", "")),
            admin_pin_hash=str(a_data.get("admin_pin_hash", "")),
        )

    def to_yaml(self, yaml_path: Path = DEFAULT_APP_CONFIG_PATH) -> Path:
        """Persist AppConfig cleanly to YAML."""
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "app": {
                "setup_completed": bool(self.setup_completed),
                "auto_start_on_boot": bool(self.auto_start_on_boot),
                "require_verification_gate": bool(self.require_verification_gate),
                "verification_required_frames": max(1, int(self.verification_required_frames)),
                "verification_timeout_s": max(0, int(self.verification_timeout_s)),
                "default_launch_mode": str(self.default_launch_mode),
                "show_debug_overlay": bool(self.show_debug_overlay),
                "hide_camera_in_user_mode": bool(self.hide_camera_in_user_mode),
                "pin_protection_enabled": bool(self.pin_protection_enabled),
                "admin_pin_salt": str(self.admin_pin_salt),
                "admin_pin_hash": str(self.admin_pin_hash),
            }
        }
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(payload, f, sort_keys=False, default_flow_style=False)
        return yaml_path


class PinManager:
    """Salted PBKDF2-HMAC-SHA256 helper/developer PIN manager (never stores plaintext)."""

    @staticmethod
    def validate_pin_format(pin: str) -> Tuple[bool, str]:
        """Require 4–6 numeric digits for a helper/developer PIN."""
        cleaned = (pin or "").strip()
        if not cleaned.isdigit() or not (4 <= len(cleaned) <= 6):
            return False, "PIN must be 4 to 6 numeric digits."
        return True, "OK"

    @staticmethod
    def hash_pin(pin: str, salt_hex: Optional[str] = None) -> Tuple[str, str]:
        """Return (salt_hex, digest_hex) using PBKDF2-HMAC-SHA256."""
        salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            pin.strip().encode("utf-8"),
            salt,
            PIN_HASH_ITERATIONS,
        )
        return salt.hex(), digest.hex()

    @classmethod
    def set_pin(cls, config: AppConfig, pin: str) -> Tuple[bool, str]:
        """Validate, hash, and enable a helper PIN on the provided AppConfig."""
        ok, msg = cls.validate_pin_format(pin)
        if not ok:
            return False, msg
        salt_hex, digest_hex = cls.hash_pin(pin)
        config.admin_pin_salt = salt_hex
        config.admin_pin_hash = digest_hex
        config.pin_protection_enabled = True
        return True, "PIN configured successfully."

    @classmethod
    def verify_pin(cls, config: AppConfig, candidate: str) -> bool:
        """Constant-time PIN verification; returns True if protection is disabled."""
        if not config.pin_protection_enabled or not config.admin_pin_hash or not config.admin_pin_salt:
            return True
        try:
            _, digest_hex = cls.hash_pin(candidate, salt_hex=config.admin_pin_salt)
            return hmac.compare_digest(digest_hex, config.admin_pin_hash)
        except Exception:
            return False

    @staticmethod
    def clear_pin(config: AppConfig) -> None:
        """Disable and clear any stored helper PIN (used for settings toggle or emergency CLI reset)."""
        config.pin_protection_enabled = False
        config.admin_pin_salt = ""
        config.admin_pin_hash = ""


class WindowsStartupManager:
    """Manages a reversible per-user Windows Startup folder launcher (no Admin needed)."""

    LAUNCHER_FILENAME = "AdaptiveEye_AutoStart.vbs"

    def __init__(
        self,
        startup_dir: Optional[Path] = None,
        project_dir: Optional[Path] = None,
        python_executable: Optional[str] = None,
    ) -> None:
        if startup_dir is not None:
            self.startup_dir = Path(startup_dir)
        else:
            appdata = os.environ.get("APPDATA", "")
            self.startup_dir = (
                Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
            )
        self.project_dir = Path(project_dir or Path.cwd()).resolve()
        self.python_executable = str(Path(python_executable or sys.executable).resolve())

    @property
    def launcher_path(self) -> Path:
        return self.startup_dir / self.LAUNCHER_FILENAME

    def is_enabled(self) -> bool:
        """Return True if the auto-start launcher script exists."""
        try:
            return self.launcher_path.exists()
        except OSError:
            return False

    def build_launcher_script(self) -> str:
        """Build a hidden-console VBScript that launches `main.py app` from the project directory."""
        # Prefer pythonw.exe when available so no black console window flashes on boot
        py_path = Path(self.python_executable)
        pyw_candidate = py_path.with_name("pythonw.exe")
        exe = str(pyw_candidate if pyw_candidate.exists() else py_path)
        main_py = str(self.project_dir / "main.py")
        cmd = f'"{exe}" "{main_py}" app'
        vbs_cmd = cmd.replace('"', '""')
        vbs_cwd = str(self.project_dir).replace('"', '""')
        return (
            'Set WshShell = CreateObject("WScript.Shell")\r\n'
            f'WshShell.CurrentDirectory = "{vbs_cwd}"\r\n'
            f'WshShell.Run "{vbs_cmd}", 0, False\r\n'
        )

    def enable(self) -> Path:
        """Install the per-user startup launcher script."""
        self.startup_dir.mkdir(parents=True, exist_ok=True)
        self.launcher_path.write_text(self.build_launcher_script(), encoding="utf-8")
        logger.info("Enabled Windows startup launcher: %s", self.launcher_path)
        return self.launcher_path

    def disable(self) -> bool:
        """Remove the per-user startup launcher script if present."""
        if self.launcher_path.exists():
            self.launcher_path.unlink()
            logger.info("Disabled Windows startup launcher: %s", self.launcher_path)
            return True
        return False

    def set_enabled(self, enabled: bool) -> bool:
        """Synchronize startup launcher state with desired boolean."""
        if enabled:
            self.enable()
            return True
        return self.disable()
