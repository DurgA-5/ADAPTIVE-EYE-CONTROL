"""Unit Tests for Facial Gesture Scroller (Eyebrow Raise UP / Mouth Open DOWN)."""

from types import SimpleNamespace
import pytest

from app.scrolling.gesture_scroller import (
    FacialGestureScroller,
    GestureScrollConfig,
    LEFT_BROW_INDICES,
    LEFT_EYE_INNER,
    LEFT_EYE_OUTER,
    LOWER_INNER_LIP,
    MOUTH_LEFT_CORNER,
    MOUTH_RIGHT_CORNER,
    RIGHT_BROW_INDICES,
    RIGHT_EYE_INNER,
    RIGHT_EYE_OUTER,
    UPPER_INNER_LIP,
)
from app.scrolling.scroller import ScrollDirection


def _mock_face_landmarks(brow_lift_px: float = 0.0, mouth_gap_px: float = 2.0, w: int = 1280, h: int = 720):
    """Create minimal 478 normalized landmarks with controllable brow height & mouth opening."""
    lms = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]

    def put(idx: int, px: float, py: float):
        lms[idx] = SimpleNamespace(x=px / w, y=py / h)

    # Rigid eye corners: each eye is 60px wide, centered at y=300
    put(RIGHT_EYE_OUTER, 500, 300)
    put(RIGHT_EYE_INNER, 560, 300)
    put(LEFT_EYE_INNER, 720, 300)
    put(LEFT_EYE_OUTER, 780, 300)

    # Eyebrows resting 40px above eyes (ratio = 40/60 = 0.667)
    brow_y = 260.0 - brow_lift_px
    for idx in RIGHT_BROW_INDICES:
        put(idx, 530, brow_y)
    for idx in LEFT_BROW_INDICES:
        put(idx, 750, brow_y)

    # Mouth corners 100px wide, inner lips separated by mouth_gap_px
    put(MOUTH_LEFT_CORNER, 590, 480)
    put(MOUTH_RIGHT_CORNER, 690, 480)
    put(UPPER_INNER_LIP, 640, 480 - mouth_gap_px / 2.0)
    put(LOWER_INNER_LIP, 640, 480 + mouth_gap_px / 2.0)
    return lms


def test_gesture_scroller_eyebrow_raise_scrolls_up():
    """Raising eyebrows above baseline should dwell briefly then scroll UP continuously."""
    ticks = []
    cfg = GestureScrollConfig(
        brow_raise_delta=0.12,
        mouth_open_delta=0.14,
        activation_delay_ms=150.0,
        scroll_interval_ms=60.0,
        base_wheel_delta=120,
    )
    scroller = FacialGestureScroller(cfg, dispatch_fn=lambda d, delta: ticks.append((d, delta)) or True)
    neutral = _mock_face_landmarks(brow_lift_px=0.0, mouth_gap_px=2.0)
    assert scroller.calibrate_baseline(neutral) is True

    # Neutral face -> no scroll
    m0 = scroller.process(neutral, timestamp=0.0)
    assert m0.direction == ScrollDirection.NONE
    assert m0.did_scroll_tick is False

    # Raise eyebrows by 12px (+0.20 ratio > +0.12 threshold)
    brows_up = _mock_face_landmarks(brow_lift_px=12.0, mouth_gap_px=2.0)
    m1 = scroller.process(brows_up, timestamp=0.10)
    assert m1.direction == ScrollDirection.UP and m1.is_scrolling is False and m1.did_scroll_tick is False

    # After activation delay (0.16s >= 0.15s) -> fires SCROLL UP!
    m2 = scroller.process(brows_up, timestamp=0.27)
    assert m2.direction == ScrollDirection.UP and m2.is_scrolling is True and m2.did_scroll_tick is True
    assert ticks == [(ScrollDirection.UP, 120)]

    # Relax face -> stops instantly
    m3 = scroller.process(neutral, timestamp=0.35)
    assert m3.direction == ScrollDirection.NONE and m3.is_scrolling is False


def test_gesture_scroller_eyebrow_lower_scrolls_down():
    """Lowering eyebrows (slight frown) should scroll DOWN smoothly and stop when relaxed."""
    ticks = []
    cfg = GestureScrollConfig(
        scroll_down_mode="brow_lower",
        brow_raise_delta=0.065,
        brow_lower_delta=0.055,
        activation_delay_ms=90.0,
        scroll_interval_ms=60.0,
        base_wheel_delta=120,
    )
    scroller = FacialGestureScroller(cfg, dispatch_fn=lambda d, delta: ticks.append((d, delta)) or True)
    neutral = _mock_face_landmarks(brow_lift_px=0.0)
    scroller.calibrate_baseline(neutral)

    # Lower eyebrows by 6px (-0.10 ratio <= -0.055 threshold)
    brows_down = _mock_face_landmarks(brow_lift_px=-6.0)
    scroller.process(brows_down, timestamp=1.00)
    m_go = scroller.process(brows_down, timestamp=1.10)
    assert m_go.direction == ScrollDirection.DOWN
    assert m_go.is_scrolling is True
    assert m_go.did_scroll_tick is True
    assert ticks == [(ScrollDirection.DOWN, 120)]

    # Second tick after interval
    m_go2 = scroller.process(brows_down, timestamp=1.17)
    assert m_go2.did_scroll_tick is True
    assert len(ticks) == 2

    # Relax face -> stops immediately
    m_stop = scroller.process(neutral, timestamp=1.22)
    assert m_stop.direction == ScrollDirection.NONE and m_stop.is_scrolling is False


def test_gesture_scroller_mouth_open_scrolls_down():
    """Optional mouth_open fallback mode should still scroll DOWN smoothly when selected."""
    ticks = []
    cfg = GestureScrollConfig(
        scroll_down_mode="mouth_open",
        brow_raise_delta=0.12,
        mouth_open_delta=0.14,
        mouth_open_min_mar=0.18,
        activation_delay_ms=150.0,
        scroll_interval_ms=60.0,
        base_wheel_delta=120,
    )
    scroller = FacialGestureScroller(cfg, dispatch_fn=lambda d, delta: ticks.append((d, delta)) or True)
    neutral = _mock_face_landmarks(brow_lift_px=0.0, mouth_gap_px=2.0)
    scroller.calibrate_baseline(neutral)

    # Open mouth to 26px gap (MAR = 0.26, delta = +0.24 >= 0.14)
    mouth_open = _mock_face_landmarks(brow_lift_px=0.0, mouth_gap_px=26.0)
    scroller.process(mouth_open, timestamp=1.00)
    m_go = scroller.process(mouth_open, timestamp=1.18)
    assert m_go.direction == ScrollDirection.DOWN
    assert m_go.is_scrolling is True
    assert m_go.did_scroll_tick is True
    assert ticks == [(ScrollDirection.DOWN, 120)]

    # Second tick after interval
    m_go2 = scroller.process(mouth_open, timestamp=1.25)
    assert m_go2.did_scroll_tick is True
    assert len(ticks) == 2

    # Close mouth -> stops immediately
    m_stop = scroller.process(neutral, timestamp=1.30)
    assert m_stop.direction == ScrollDirection.NONE and m_stop.is_scrolling is False


def test_gesture_scroller_auto_calibrates_and_ignores_disabled():
    """Auto-calibration should lock resting baseline after warmup frames."""
    scroller = FacialGestureScroller(GestureScrollConfig(baseline_warmup_frames=3))
    neutral = _mock_face_landmarks()
    for _ in range(2):
        assert scroller.process(neutral).is_calibrated is False
    scroller.process(neutral)
    assert scroller.baseline_brow is not None and scroller.baseline_mouth is not None

    scroller.config.enable_gesture_scrolling = False
    mouth_open = _mock_face_landmarks(mouth_gap_px=30.0)
    m = scroller.process(mouth_open)
    assert m.direction == ScrollDirection.NONE and m.did_scroll_tick is False
