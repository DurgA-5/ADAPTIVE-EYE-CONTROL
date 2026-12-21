"""AdaptiveEye - Facial Gesture Continuous Scroller (Eyebrow Raise ↑ / Mouth Open ↓).

Zero edge aiming, zero clicking, zero neck strain:
  - Raise Eyebrows UP  -> Smooth continuous SCROLL UP
  - Open Mouth slightly -> Smooth continuous SCROLL DOWN
  - Relax face          -> Stops immediately

Uses rigid skeletal eye-corner anchors (NOT eyelids!) so blinking to click never
causes accidental eyebrow-raise scrolling, and uses distance-invariant ratios so
leaning forward or backward doesn't drift thresholds.
"""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from app.core.logger import get_logger
from app.core.voice_announcer import announce_scroll_down, announce_scroll_up
from app.scrolling.scroller import ScrollDirection, ScrollDispatcher, WHEEL_DELTA

logger = get_logger("GestureScroller")

# MediaPipe 478 Face Mesh landmark indices
# Rigid eye corners (immune to blinking!)
RIGHT_EYE_OUTER = 33
RIGHT_EYE_INNER = 133
LEFT_EYE_INNER = 362
LEFT_EYE_OUTER = 263

# Eyebrow arch landmarks
RIGHT_BROW_INDICES = (66, 105, 107)
LEFT_BROW_INDICES = (296, 334, 336)

# Inner lip & mouth corner landmarks
UPPER_INNER_LIP = 13
LOWER_INNER_LIP = 14
MOUTH_LEFT_CORNER = 61
MOUTH_RIGHT_CORNER = 291


@dataclass
class GestureScrollConfig:
    """Strongly-typed parameters for Eyebrow-Up / Mouth-Open continuous scrolling."""

    enable_gesture_scrolling: bool = True
    scroll_down_mode: str = "brow_lower"   # "brow_lower" (Eyebrows DOWN) or "mouth_open"
    brow_raise_delta: float = 0.065        # Comfortable eyebrow lift above neutral baseline -> UP
    brow_lower_delta: float = 0.055        # Subtle eyebrow lower/frown below neutral baseline -> DOWN
    mouth_open_delta: float = 0.065        # Optional mouth_open fallback delta
    mouth_open_min_mar: float = 0.085      # Optional mouth_open MAR floor
    activation_delay_ms: float = 90.0      # Responsive hold rejecting micro-expressions
    scroll_interval_ms: float = 60.0       # Continuous wheel tick interval
    base_wheel_delta: int = WHEEL_DELTA    # Standard wheel notch per tick (120)
    baseline_warmup_frames: int = 12       # Fast auto-calibration frames if baseline not locked
    enable_sound_feedback: bool = True     # Speak "Scroll Up" / "Scroll Down" (rate-limited)

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "GestureScrollConfig":
        if not yaml_path.exists():
            return cls()
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        s_data = data.get("scrolling", {})
        return cls(
            enable_gesture_scrolling=bool(s_data.get("enable_gesture_scrolling", True)),
            scroll_down_mode=str(s_data.get("scroll_down_mode", "brow_lower")),
            brow_raise_delta=float(s_data.get("brow_raise_delta", 0.065)),
            brow_lower_delta=float(s_data.get("brow_lower_delta", 0.055)),
            mouth_open_delta=float(s_data.get("mouth_open_delta", 0.065)),
            mouth_open_min_mar=float(s_data.get("mouth_open_min_mar", 0.085)),
            activation_delay_ms=float(s_data.get("gesture_activation_delay_ms", 90.0)),
            scroll_interval_ms=float(s_data.get("scroll_interval_ms", 60.0)),
            base_wheel_delta=int(s_data.get("base_wheel_delta", WHEEL_DELTA)),
            baseline_warmup_frames=int(s_data.get("gesture_baseline_warmup_frames", 12)),
            enable_sound_feedback=bool(s_data.get("enable_sound_feedback", True)),
        )


@dataclass
class GestureScrollMetrics:
    """Computed distance-invariant facial expression ratios."""

    brow_lift_ratio: float = 0.0
    mouth_aspect_ratio: float = 0.0
    brow_delta: float = 0.0
    mouth_delta: float = 0.0
    direction: ScrollDirection = ScrollDirection.NONE
    is_scrolling: bool = False
    is_calibrated: bool = False
    did_scroll_tick: bool = False
    status_message: str = "Ready"


class FacialGestureScroller:
    """Self-calibrating eyebrow-raise (UP) & mouth-open (DOWN) continuous scroller."""

    def __init__(
        self,
        config: Optional[GestureScrollConfig] = None,
        dispatch_fn: Optional[Callable[[ScrollDirection, int], bool]] = None,
    ) -> None:
        self.config = config or GestureScrollConfig()
        self._scroll_dispatcher = ScrollDispatcher()
        self._dispatch = dispatch_fn or self._default_dispatch

        self.baseline_brow: Optional[float] = None
        self.baseline_mouth: Optional[float] = None
        self._warmup_brow: List[float] = []
        self._warmup_mouth: List[float] = []

        self._active_dir: ScrollDirection = ScrollDirection.NONE
        self._dir_entry_time: Optional[float] = None
        self._last_tick_time: float = -999.0

    def _default_dispatch(self, direction: ScrollDirection, wheel_delta: int) -> bool:
        """Dispatch scroll wheel directly at current cursor position without moving cursor."""
        if direction == ScrollDirection.NONE:
            return False
        signed_delta = int(abs(wheel_delta)) if direction == ScrollDirection.UP else -int(abs(wheel_delta))
        ok = self._scroll_dispatcher.dispatch_scroll(signed_delta)
        if ok and self.config.enable_sound_feedback:
            if direction == ScrollDirection.UP:
                announce_scroll_up()
            else:
                announce_scroll_down()
        return ok

        self.baseline_brow: Optional[float] = None
        self.baseline_mouth: Optional[float] = None
        self._warmup_brow: List[float] = []
        self._warmup_mouth: List[float] = []

        self._active_dir: ScrollDirection = ScrollDirection.NONE
        self._dir_entry_time: Optional[float] = None
        self._last_tick_time: float = -999.0

    def reset(self, reset_baseline: bool = False) -> None:
        """Reset active gesture timers (optionally clearing calibrated resting baselines)."""
        self._active_dir = ScrollDirection.NONE
        self._dir_entry_time = None
        self._last_tick_time = -999.0
        if reset_baseline:
            self.baseline_brow = None
            self.baseline_mouth = None
            self._warmup_brow.clear()
            self._warmup_mouth.clear()

    @staticmethod
    def compute_ratios(
        landmarks: Sequence,
        img_w: int = 1280,
        img_h: int = 720,
    ) -> Optional[Tuple[float, float]]:
        """Compute (brow_lift_ratio, mouth_aspect_ratio) in isotropic pixel space.

        Returns None if required landmarks are missing.
        """
        if not landmarks or len(landmarks) < 370:
            return None

        def px(idx: int) -> Tuple[float, float]:
            lm = landmarks[idx]
            return float(lm.x) * float(img_w), float(lm.y) * float(img_h)

        # Rigid eye-corner references (unaffected by eye blinks!)
        r_out = px(RIGHT_EYE_OUTER)
        r_in = px(RIGHT_EYE_INNER)
        l_in = px(LEFT_EYE_INNER)
        l_out = px(LEFT_EYE_OUTER)

        r_eye_w = float(np.hypot(r_out[0] - r_in[0], r_out[1] - r_in[1]))
        l_eye_w = float(np.hypot(l_out[0] - l_in[0], l_out[1] - l_in[1]))
        if r_eye_w < 8.0 or l_eye_w < 8.0:
            return None

        r_mid_y = (r_out[1] + r_in[1]) * 0.5
        l_mid_y = (l_out[1] + l_in[1]) * 0.5
        r_brow_y = float(np.mean([px(i)[1] for i in RIGHT_BROW_INDICES]))
        l_brow_y = float(np.mean([px(i)[1] for i in LEFT_BROW_INDICES]))

        # Image Y decreases upward, so raising eyebrows increases (eye_mid_y - brow_y)
        r_blr = (r_mid_y - r_brow_y) / r_eye_w
        l_blr = (l_mid_y - l_brow_y) / l_eye_w
        brow_lift_ratio = (r_blr + l_blr) * 0.5

        # Mouth Aspect Ratio (MAR): vertical inner-lip gap / mouth width
        lip_up = px(UPPER_INNER_LIP)
        lip_dn = px(LOWER_INNER_LIP)
        m_left = px(MOUTH_LEFT_CORNER)
        m_right = px(MOUTH_RIGHT_CORNER)

        mouth_w = float(np.hypot(m_right[0] - m_left[0], m_right[1] - m_left[1]))
        if mouth_w < 10.0:
            return None
        mouth_h = float(np.hypot(lip_dn[0] - lip_up[0], lip_dn[1] - lip_up[1]))
        mouth_aspect_ratio = mouth_h / mouth_w

        return round(brow_lift_ratio, 4), round(mouth_aspect_ratio, 4)

    def calibrate_baseline(self, landmarks: Sequence, img_w: int = 1280, img_h: int = 720) -> bool:
        """Lock current relaxed expression as neutral resting baseline."""
        ratios = self.compute_ratios(landmarks, img_w, img_h)
        if ratios is None:
            return False
        brow_val, mouth_val = ratios
        # Clamp resting mouth baseline so talking/open mouth during startup never poisons threshold
        self.baseline_brow = brow_val
        self.baseline_mouth = min(mouth_val, 0.08)
        self._warmup_brow.clear()
        self._warmup_mouth.clear()
        self.reset(reset_baseline=False)
        logger.info(
            "FacialGestureScroller baseline locked: brow=%.3f, mouth=%.3f",
            self.baseline_brow,
            self.baseline_mouth,
        )
        return True

    def set_baseline(self, brow_ratio: float, mouth_ratio: float) -> None:
        """Explicitly set resting baseline ratios (useful for tests & calibration)."""
        self.baseline_brow = float(brow_ratio)
        self.baseline_mouth = float(mouth_ratio)
        self._warmup_brow.clear()
        self._warmup_mouth.clear()

    def process(
        self,
        landmarks: Optional[Sequence],
        img_w: int = 1280,
        img_h: int = 720,
        is_active: bool = True,
        timestamp: Optional[float] = None,
    ) -> GestureScrollMetrics:
        """Evaluate facial gestures and emit continuous scroll wheel ticks."""
        if not self.config.enable_gesture_scrolling or not is_active or not landmarks:
            self.reset(reset_baseline=False)
            return GestureScrollMetrics(
                is_calibrated=(self.baseline_brow is not None),
                status_message="Scroll Idle",
            )

        ratios = self.compute_ratios(landmarks, img_w, img_h)
        if ratios is None:
            self.reset(reset_baseline=False)
            return GestureScrollMetrics(
                is_calibrated=(self.baseline_brow is not None),
                status_message="Landmarks Unavailable",
            )

        blr, mar = ratios

        # Auto-calibrate neutral baseline over first N relaxed frames if not locked yet
        if self.baseline_brow is None or self.baseline_mouth is None:
            self._warmup_brow.append(blr)
            self._warmup_mouth.append(mar)
            needed = max(1, self.config.baseline_warmup_frames)
            if len(self._warmup_brow) >= needed:
                self.baseline_brow = float(np.median(self._warmup_brow))
                self.baseline_mouth = min(float(np.median(self._warmup_mouth)), 0.08)
                self._warmup_brow.clear()
                self._warmup_mouth.clear()
                logger.info(
                    "FacialGestureScroller auto-calibrated: brow=%.3f, mouth=%.3f",
                    self.baseline_brow,
                    self.baseline_mouth,
                )
            return GestureScrollMetrics(
                brow_lift_ratio=blr,
                mouth_aspect_ratio=mar,
                is_calibrated=False,
                status_message=f"Calibrating neutral face ({len(self._warmup_brow)}/{needed})",
            )

        brow_delta = blr - self.baseline_brow
        mouth_delta = mar - self.baseline_mouth

        # Classify deliberate gesture
        brow_up_triggered = brow_delta >= self.config.brow_raise_delta
        detected = ScrollDirection.NONE
        if self.config.scroll_down_mode == "mouth_open":
            mouth_triggered = (
                mouth_delta >= self.config.mouth_open_delta and mar >= self.config.mouth_open_min_mar
            )
            if brow_up_triggered and mouth_triggered:
                brow_strength = brow_delta / max(1e-4, self.config.brow_raise_delta)
                mouth_strength = mouth_delta / max(1e-4, self.config.mouth_open_delta)
                detected = ScrollDirection.DOWN if mouth_strength >= brow_strength else ScrollDirection.UP
            elif mouth_triggered:
                detected = ScrollDirection.DOWN
            elif brow_up_triggered:
                detected = ScrollDirection.UP
        else:
            # Symmetrical Eyebrow Mode: Brows UP -> Scroll UP | Brows DOWN (frown) -> Scroll DOWN
            brow_down_triggered = brow_delta <= -self.config.brow_lower_delta
            if brow_up_triggered:
                detected = ScrollDirection.UP
            elif brow_down_triggered:
                detected = ScrollDirection.DOWN

        now = time.perf_counter() if timestamp is None else timestamp

        if detected == ScrollDirection.NONE:
            self.reset(reset_baseline=False)
            return GestureScrollMetrics(
                brow_lift_ratio=blr,
                mouth_aspect_ratio=mar,
                brow_delta=round(brow_delta, 4),
                mouth_delta=round(mouth_delta, 4),
                direction=ScrollDirection.NONE,
                is_scrolling=False,
                is_calibrated=True,
                did_scroll_tick=False,
                status_message="Neutral (Scroll Stopped)",
            )

        if detected != self._active_dir:
            self._active_dir = detected
            self._dir_entry_time = now
            return GestureScrollMetrics(
                brow_lift_ratio=blr,
                mouth_aspect_ratio=mar,
                brow_delta=round(brow_delta, 4),
                mouth_delta=round(mouth_delta, 4),
                direction=detected,
                is_scrolling=False,
                is_calibrated=True,
                did_scroll_tick=False,
                status_message=f"Holding {detected.value}...",
            )

        elapsed_ms = (now - (self._dir_entry_time if self._dir_entry_time is not None else now)) * 1000.0
        if elapsed_ms < self.config.activation_delay_ms:
            return GestureScrollMetrics(
                brow_lift_ratio=blr,
                mouth_aspect_ratio=mar,
                brow_delta=round(brow_delta, 4),
                mouth_delta=round(mouth_delta, 4),
                direction=detected,
                is_scrolling=False,
                is_calibrated=True,
                did_scroll_tick=False,
                status_message=f"Holding {detected.value}...",
            )

        interval_s = max(0.03, self.config.scroll_interval_ms / 1000.0)
        did_tick = False
        if now - self._last_tick_time >= interval_s:
            self._dispatch(detected, self.config.base_wheel_delta)
            self._last_tick_time = now
            did_tick = True

        if detected == ScrollDirection.UP:
            label = "SCROLL UP (Brows Up)"
        elif self.config.scroll_down_mode == "mouth_open":
            label = "SCROLL DOWN (Mouth)"
        else:
            label = "SCROLL DOWN (Brows Down)"
        return GestureScrollMetrics(
            brow_lift_ratio=blr,
            mouth_aspect_ratio=mar,
            brow_delta=round(brow_delta, 4),
            mouth_delta=round(mouth_delta, 4),
            direction=detected,
            is_scrolling=True,
            is_calibrated=True,
            did_scroll_tick=did_tick,
            status_message=label,
        )
