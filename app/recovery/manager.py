"""AdaptiveEye - Module 15: Fail-Safe Recovery & Self-Healing Pipeline.

Provides automatic camera disconnect/reconnect watching with exponential backoff,
graceful occlusion recovery (rubbing eyes, sneezing, looking away) with warmup
re-anchoring, landmark sanity validation, and single-frame gaze spike rejection.
"""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import math
from pathlib import Path
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

from app.core.logger import get_logger

logger = get_logger("RecoveryManager")


class SystemHealthState(Enum):
    """Operational health state of the AdaptiveEye tracking pipeline."""

    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    OCCLUDED = "OCCLUDED"
    RECONNECTING = "RECONNECTING"
    RECOVERING = "RECOVERING"
    FAILED = "FAILED"


@dataclass
class RecoveryConfig:
    """Strongly-typed parameters for fail-safe recovery and self-healing."""

    enable_recovery: bool = True

    max_consecutive_frame_drops: int = 5
    max_reconnect_attempts: int = 5
    reconnect_base_delay_s: float = 0.5
    reconnect_max_delay_s: float = 4.0

    occlusion_hold_frames: int = 6
    recovery_warmup_frames: int = 5
    auto_reset_stabilizer_on_recovery: bool = True

    max_gaze_jump_px: float = 650.0
    max_anomaly_streak: int = 3
    landmark_min_bound: float = -0.25
    landmark_max_bound: float = 1.25

    max_event_history: int = 50
    log_recovery_events: bool = True

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "RecoveryConfig":
        """Load recovery configuration from YAML with safe defaults."""
        if not yaml_path.exists():
            logger.warning("Recovery config not found at %s; using defaults.", yaml_path)
            return cls()
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        r_data = data.get("recovery", {})
        return cls(
            enable_recovery=bool(r_data.get("enable_recovery", True)),
            max_consecutive_frame_drops=int(r_data.get("max_consecutive_frame_drops", 5)),
            max_reconnect_attempts=int(r_data.get("max_reconnect_attempts", 5)),
            reconnect_base_delay_s=float(r_data.get("reconnect_base_delay_s", 0.5)),
            reconnect_max_delay_s=float(r_data.get("reconnect_max_delay_s", 4.0)),
            occlusion_hold_frames=int(r_data.get("occlusion_hold_frames", 6)),
            recovery_warmup_frames=int(r_data.get("recovery_warmup_frames", 5)),
            auto_reset_stabilizer_on_recovery=bool(r_data.get("auto_reset_stabilizer_on_recovery", True)),
            max_gaze_jump_px=float(r_data.get("max_gaze_jump_px", 650.0)),
            max_anomaly_streak=int(r_data.get("max_anomaly_streak", 3)),
            landmark_min_bound=float(r_data.get("landmark_min_bound", -0.25)),
            landmark_max_bound=float(r_data.get("landmark_max_bound", 1.25)),
            max_event_history=int(r_data.get("max_event_history", 50)),
            log_recovery_events=bool(r_data.get("log_recovery_events", True)),
        )


@dataclass
class RecoveryEvent:
    """Recorded state transition or self-healing action."""

    timestamp: float
    event_type: str
    previous_state: SystemHealthState
    new_state: SystemHealthState
    message: str


@dataclass
class RecoveryDecision:
    """Per-frame decision produced by RecoveryManager.evaluate_frame()."""

    health_state: SystemHealthState
    is_safe_to_move: bool
    should_reset_stabilizer: bool
    is_anomaly_rejected: bool
    safe_x: int
    safe_y: int
    consecutive_occlusion_frames: int = 0
    warmup_progress: int = 0
    total_recoveries: int = 0
    total_anomalies_rejected: int = 0
    status_message: str = "Healthy"


class CameraWatchdog:
    """Monitors camera stream integrity and performs exponential-backoff reconnects."""

    def __init__(
        self,
        config: Optional[RecoveryConfig] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config or RecoveryConfig()
        self._sleep = sleep_fn
        self.consecutive_drops: int = 0
        self.reconnect_attempts: int = 0
        self.total_reconnects: int = 0
        self.state: SystemHealthState = SystemHealthState.HEALTHY

    def reset(self) -> None:
        """Reset drop and reconnect counters."""
        self.consecutive_drops = 0
        self.reconnect_attempts = 0
        self.state = SystemHealthState.HEALTHY

    def compute_backoff_delay(self, attempt: int) -> float:
        """Compute bounded exponential backoff delay in seconds for 1-indexed attempt."""
        exponent = max(0, attempt - 1)
        delay = self.config.reconnect_base_delay_s * (2.0 ** exponent)
        return min(self.config.reconnect_max_delay_s, delay)

    def attempt_reconnect(self, camera: Any) -> bool:
        """Safely restart the camera device using bounded exponential backoff."""
        if not self.config.enable_recovery:
            self.state = SystemHealthState.FAILED
            return False

        self.state = SystemHealthState.RECONNECTING
        max_attempts = max(1, self.config.max_reconnect_attempts)

        while self.reconnect_attempts < max_attempts:
            self.reconnect_attempts += 1
            delay = self.compute_backoff_delay(self.reconnect_attempts)
            if self.config.log_recovery_events:
                logger.warning(
                    "Camera disconnect detected. Reconnect attempt %d/%d in %.2fs...",
                    self.reconnect_attempts,
                    max_attempts,
                    delay,
                )
            self._sleep(delay)

            try:
                camera.stop()
            except Exception as exc:
                logger.debug("Ignoring error during camera stop on reconnect: %s", exc)

            try:
                camera.start()
                if getattr(camera, "is_opened", False):
                    self.consecutive_drops = 0
                    self.reconnect_attempts = 0
                    self.total_reconnects += 1
                    self.state = SystemHealthState.HEALTHY
                    if self.config.log_recovery_events:
                        logger.info("Camera reconnected successfully (total reconnects=%d).", self.total_reconnects)
                    return True
            except Exception as exc:
                logger.warning("Reconnect attempt %d failed: %s", self.reconnect_attempts, exc)

        self.state = SystemHealthState.FAILED
        logger.error("Camera reconnect failed after %d attempts.", max_attempts)
        return False

    def read_frame_safe(self, camera: Any) -> Tuple[bool, Optional[np.ndarray], bool]:
        """Read a frame safely, automatically attempting reconnect after sustained drops.

        Returns:
            Tuple of (success, frame_or_none, did_reconnect).
        """
        if not getattr(camera, "is_opened", False):
            if self.state == SystemHealthState.FAILED:
                return False, None, False
            reconnected = self.attempt_reconnect(camera)
            if not reconnected:
                return False, None, False
            ok, frame = camera.read_frame()
            return bool(ok and frame is not None), frame, True

        ok, frame = camera.read_frame()
        if ok and frame is not None and frame.size > 0:
            self.consecutive_drops = 0
            if self.state == SystemHealthState.DEGRADED:
                self.state = SystemHealthState.HEALTHY
            return True, frame, False

        self.consecutive_drops += 1
        drop_limit = max(1, self.config.max_consecutive_frame_drops)

        if self.consecutive_drops < drop_limit:
            self.state = SystemHealthState.DEGRADED
            return False, None, False

        reconnected = self.attempt_reconnect(camera)
        if not reconnected:
            return False, None, False

        ok_after, frame_after = camera.read_frame()
        if ok_after and frame_after is not None and frame_after.size > 0:
            return True, frame_after, True
        return False, None, True


class RecoveryManager:
    """Self-healing guard for occlusion recovery, landmark validation, and spike rejection."""

    def __init__(self, config: Optional[RecoveryConfig] = None) -> None:
        self.config = config or RecoveryConfig()
        self.state: SystemHealthState = SystemHealthState.HEALTHY
        self._has_safe_pos: bool = False
        self._last_safe_x: int = 960
        self._last_safe_y: int = 540
        self._occlusion_frames: int = 0
        self._warmup_frames: int = 0
        self._anomaly_streak: int = 0
        self.total_recoveries: int = 0
        self.total_anomalies_rejected: int = 0
        self.total_occlusion_events: int = 0
        self.total_landmark_failures: int = 0
        self.events: Deque[RecoveryEvent] = deque(maxlen=max(10, self.config.max_event_history))

        logger.info(
            "RecoveryManager initialized (enabled=%s, occlusion_hold=%d, warmup=%d, max_jump=%.0fpx)",
            self.config.enable_recovery,
            self.config.occlusion_hold_frames,
            self.config.recovery_warmup_frames,
            self.config.max_gaze_jump_px,
        )

    def reset(self) -> None:
        """Reset all health tracking and counters to clean initial state."""
        self.state = SystemHealthState.HEALTHY
        self._has_safe_pos = False
        self._occlusion_frames = 0
        self._warmup_frames = 0
        self._anomaly_streak = 0

    def _transition(self, new_state: SystemHealthState, event_type: str, message: str) -> None:
        """Record a health state transition."""
        if new_state == self.state:
            return
        prev = self.state
        self.state = new_state
        evt = RecoveryEvent(
            timestamp=time.time(),
            event_type=event_type,
            previous_state=prev,
            new_state=new_state,
            message=message,
        )
        self.events.append(evt)
        if self.config.log_recovery_events:
            logger.info("Health transition %s -> %s [%s]: %s", prev.value, new_state.value, event_type, message)

    def record_camera_reconnect(self) -> None:
        """Record successful camera recovery and enter warmup state."""
        self.total_recoveries += 1
        self._warmup_frames = 0
        self._occlusion_frames = 0
        self._anomaly_streak = 0
        self._transition(SystemHealthState.RECOVERING, "CAMERA_RECONNECT", "Camera restored; warming up tracking")

    def validate_landmarks(self, landmarks: Optional[Sequence[Any]]) -> bool:
        """Verify facial landmarks contain finite, bounded normalized coordinates."""
        if landmarks is None or len(landmarks) == 0:
            return True  # No landmarks supplied to validate

        lo = self.config.landmark_min_bound
        hi = self.config.landmark_max_bound
        for lm in landmarks:
            x = getattr(lm, "x", None)
            y = getattr(lm, "y", None)
            if x is None or y is None:
                return False
            if not (math.isfinite(float(x)) and math.isfinite(float(y))):
                return False
            if float(x) < lo or float(x) > hi or float(y) < lo or float(y) > hi:
                return False
        return True

    def evaluate_frame(
        self,
        gaze_x: int,
        gaze_y: int,
        is_gaze_valid: bool,
        has_eyes: bool,
        landmarks: Optional[Sequence[Any]] = None,
        monitor_w: int = 1920,
        monitor_h: int = 1080,
    ) -> RecoveryDecision:
        """Evaluate tracking health and emit safe coordinates and recovery instructions."""
        clamped_x = int(np.clip(gaze_x, 0, max(1, monitor_w) - 1))
        clamped_y = int(np.clip(gaze_y, 0, max(1, monitor_h) - 1))

        if not self.config.enable_recovery:
            self._last_safe_x = clamped_x
            self._last_safe_y = clamped_y
            self._has_safe_pos = True
            return RecoveryDecision(
                health_state=SystemHealthState.HEALTHY,
                is_safe_to_move=is_gaze_valid,
                should_reset_stabilizer=False,
                is_anomaly_rejected=False,
                safe_x=clamped_x,
                safe_y=clamped_y,
                status_message="Recovery Disabled",
            )

        # 1. Landmark Sanity Check (NaN / Inf / corrupted geometry)
        if not self.validate_landmarks(landmarks):
            self.total_landmark_failures += 1
            self.total_anomalies_rejected += 1
            self._occlusion_frames += 1
            self._warmup_frames = 0
            if self._occlusion_frames >= self.config.occlusion_hold_frames:
                self._transition(SystemHealthState.OCCLUDED, "LANDMARK_CORRUPT", "Invalid landmarks; holding cursor")
            else:
                self._transition(SystemHealthState.DEGRADED, "LANDMARK_CORRUPT", "Corrupted landmark frame skipped")
            return RecoveryDecision(
                health_state=self.state,
                is_safe_to_move=False,
                should_reset_stabilizer=False,
                is_anomaly_rejected=True,
                safe_x=self._last_safe_x,
                safe_y=self._last_safe_y,
                consecutive_occlusion_frames=self._occlusion_frames,
                total_recoveries=self.total_recoveries,
                total_anomalies_rejected=self.total_anomalies_rejected,
                status_message="Corrupted Landmarks - Holding Cursor",
            )

        # 2. Occlusion Handling (eyes lost / rubbed / turned away)
        if not has_eyes:
            self._occlusion_frames += 1
            self._warmup_frames = 0
            self._anomaly_streak = 0
            if self._occlusion_frames >= self.config.occlusion_hold_frames:
                if self.state != SystemHealthState.OCCLUDED:
                    self.total_occlusion_events += 1
                    self._transition(
                        SystemHealthState.OCCLUDED,
                        "OCCLUSION_START",
                        f"Eyes lost for {self._occlusion_frames} frames; cursor paused",
                    )
            else:
                self._transition(SystemHealthState.DEGRADED, "EYES_LOST", "Temporary tracking loss")
            return RecoveryDecision(
                health_state=self.state,
                is_safe_to_move=False,
                should_reset_stabilizer=False,
                is_anomaly_rejected=False,
                safe_x=self._last_safe_x,
                safe_y=self._last_safe_y,
                consecutive_occlusion_frames=self._occlusion_frames,
                total_recoveries=self.total_recoveries,
                total_anomalies_rejected=self.total_anomalies_rejected,
                status_message="Occluded - Holding Safe Position",
            )

        # 3. Eyes Visible — Handle Recovery Warmup if returning from occlusion or reconnect
        if self.state in (SystemHealthState.OCCLUDED, SystemHealthState.RECOVERING):
            if self.state == SystemHealthState.OCCLUDED:
                self._warmup_frames = 0
                self._transition(SystemHealthState.RECOVERING, "OCCLUSION_END", "Eyes reacquired; stabilizing")

            if is_gaze_valid:
                self._warmup_frames += 1
                if self._warmup_frames >= max(1, self.config.recovery_warmup_frames):
                    self._occlusion_frames = 0
                    self._warmup_frames = 0
                    self._anomaly_streak = 0
                    self._last_safe_x = clamped_x
                    self._last_safe_y = clamped_y
                    self._has_safe_pos = True
                    self.total_recoveries += 1
                    self._transition(SystemHealthState.HEALTHY, "RECOVERED", "Tracking stabilized and re-anchored")
                    return RecoveryDecision(
                        health_state=SystemHealthState.HEALTHY,
                        is_safe_to_move=True,
                        should_reset_stabilizer=self.config.auto_reset_stabilizer_on_recovery,
                        is_anomaly_rejected=False,
                        safe_x=clamped_x,
                        safe_y=clamped_y,
                        total_recoveries=self.total_recoveries,
                        total_anomalies_rejected=self.total_anomalies_rejected,
                        status_message="Recovered - Tracking Active",
                    )

            return RecoveryDecision(
                health_state=SystemHealthState.RECOVERING,
                is_safe_to_move=False,
                should_reset_stabilizer=False,
                is_anomaly_rejected=False,
                safe_x=self._last_safe_x,
                safe_y=self._last_safe_y,
                consecutive_occlusion_frames=self._occlusion_frames,
                warmup_progress=self._warmup_frames,
                total_recoveries=self.total_recoveries,
                total_anomalies_rejected=self.total_anomalies_rejected,
                status_message=f"Recovering ({self._warmup_frames}/{self.config.recovery_warmup_frames})",
            )

        # Normal blink/invalid frame while eyes are present — hold last safe position without counting occlusion
        if not is_gaze_valid:
            return RecoveryDecision(
                health_state=self.state,
                is_safe_to_move=False,
                should_reset_stabilizer=False,
                is_anomaly_rejected=False,
                safe_x=self._last_safe_x,
                safe_y=self._last_safe_y,
                total_recoveries=self.total_recoveries,
                total_anomalies_rejected=self.total_anomalies_rejected,
                status_message="Blink / Invalid Gaze - Holding",
            )

        # 4. Gaze Spike Anomaly Filter (rejects single-frame jitter teleportation while permitting real saccades)
        if self._has_safe_pos:
            jump_dist = float(np.hypot(clamped_x - self._last_safe_x, clamped_y - self._last_safe_y))
            if jump_dist > self.config.max_gaze_jump_px:
                self._anomaly_streak += 1
                if self._anomaly_streak < max(1, self.config.max_anomaly_streak):
                    self.total_anomalies_rejected += 1
                    self._transition(
                        SystemHealthState.DEGRADED,
                        "GAZE_SPIKE",
                        f"Rejected spike ({jump_dist:.0f}px > {self.config.max_gaze_jump_px:.0f}px)",
                    )
                    return RecoveryDecision(
                        health_state=SystemHealthState.DEGRADED,
                        is_safe_to_move=False,
                        should_reset_stabilizer=False,
                        is_anomaly_rejected=True,
                        safe_x=self._last_safe_x,
                        safe_y=self._last_safe_y,
                        total_recoveries=self.total_recoveries,
                        total_anomalies_rejected=self.total_anomalies_rejected,
                        status_message=f"Spike Filtered ({jump_dist:.0f}px)",
                    )
                # Sustained intentional saccade across multiple frames — accept cleanly
                self._anomaly_streak = 0
            else:
                self._anomaly_streak = 0

        # 5. Valid & Healthy Frame
        self._occlusion_frames = 0
        self._last_safe_x = clamped_x
        self._last_safe_y = clamped_y
        self._has_safe_pos = True
        if self.state != SystemHealthState.HEALTHY:
            self._transition(SystemHealthState.HEALTHY, "STABILIZED", "Normal tracking resumed")

        return RecoveryDecision(
            health_state=SystemHealthState.HEALTHY,
            is_safe_to_move=True,
            should_reset_stabilizer=False,
            is_anomaly_rejected=False,
            safe_x=clamped_x,
            safe_y=clamped_y,
            total_recoveries=self.total_recoveries,
            total_anomalies_rejected=self.total_anomalies_rejected,
            status_message="Healthy",
        )

    def get_summary(self) -> Dict[str, Any]:
        """Return diagnostic health summary for telemetry and GUI displays."""
        return {
            "health_state": self.state.value,
            "total_recoveries": self.total_recoveries,
            "total_occlusion_events": self.total_occlusion_events,
            "total_anomalies_rejected": self.total_anomalies_rejected,
            "total_landmark_failures": self.total_landmark_failures,
            "recent_event_count": len(self.events),
            "last_event": self.events[-1].message if self.events else None,
        }

    @staticmethod
    def draw_recovery_hud(
        canvas: np.ndarray,
        decision: RecoveryDecision,
        position: Tuple[int, int] = (12, 102),
    ) -> np.ndarray:
        """Render compact health & recovery status badge on the live camera feed."""
        if canvas is None or canvas.size == 0:
            return canvas

        color_map = {
            SystemHealthState.HEALTHY: (0, 230, 110),
            SystemHealthState.DEGRADED: (0, 200, 255),
            SystemHealthState.OCCLUDED: (0, 140, 255),
            SystemHealthState.RECOVERING: (255, 220, 0),
            SystemHealthState.RECONNECTING: (0, 100, 255),
            SystemHealthState.FAILED: (0, 0, 255),
        }
        badge_color = color_map.get(decision.health_state, (200, 200, 200))
        x, y = position
        text = f"Health: {decision.health_state.value}"
        if decision.health_state == SystemHealthState.RECOVERING:
            text += f" | {decision.status_message}"
        elif decision.total_recoveries > 0 or decision.total_anomalies_rejected > 0:
            text += f" | Rec:{decision.total_recoveries} Flt:{decision.total_anomalies_rejected}"

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(canvas, (x - 4, y - th - 5), (x + tw + 6, y + 5), (18, 18, 22), -1)
        cv2.rectangle(canvas, (x - 4, y - th - 5), (x + tw + 6, y + 5), badge_color, 1)
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, badge_color, 1, cv2.LINE_AA)
        return canvas
