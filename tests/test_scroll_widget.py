"""Unit Tests for Floating Always-On-Top Mini Scroll Widget (▲ / ▼)."""

from app.scrolling.scroller import ScrollDirection
from app.scrolling.widget import FloatingScrollLogic


def test_scroll_widget_hit_test_and_bounds():
    """Hit-testing should cleanly distinguish UP, DOWN, and outside regions."""
    logic = FloatingScrollLogic(screen_w=1920, screen_h=1080, width=56, height=168, edge_margin=8)

    # Inside ▲ UP button
    ux0, uy0, ux1, uy1 = logic.up_rect
    assert logic.hit_test((ux0 + ux1) // 2, (uy0 + uy1) // 2) == ScrollDirection.UP

    # Inside ▼ DOWN button
    dx0, dy0, dx1, dy1 = logic.down_rect
    assert logic.hit_test((dx0 + dx1) // 2, (dy0 + dy1) // 2) == ScrollDirection.DOWN

    # Screen center (reading text) must NEVER trigger scroll
    assert logic.hit_test(960, 540) == ScrollDirection.NONE
    # Top browser tabs & bottom taskbar must NEVER trigger scroll
    assert logic.hit_test(960, 15) == ScrollDirection.NONE
    assert logic.hit_test(960, 1060) == ScrollDirection.NONE


def test_scroll_widget_dwell_activation_and_continuous_ticks():
    """Looking at ▲/▼ should dwell smoothly, then fire continuous scroll ticks until gaze leaves."""
    dispatched = []
    logic = FloatingScrollLogic(
        screen_w=1920,
        screen_h=1080,
        activation_delay_ms=200.0,
        scroll_interval_ms=70.0,
        wheel_delta=120,
        dispatch_fn=lambda d, delta: dispatched.append((d, delta)) or True,
    )
    ux = (logic.up_rect[0] + logic.up_rect[2]) // 2
    uy = (logic.up_rect[1] + logic.up_rect[3]) // 2

    # Entry at t=0.0 -> waiting, no tick yet
    d, fired, prog = logic.update(ux, uy, timestamp=0.0)
    assert d == ScrollDirection.UP and fired is False and prog == 0.0

    # Mid-dwell at t=0.10 -> 50% progress, no tick yet
    d, fired, prog = logic.update(ux, uy, timestamp=0.10)
    assert d == ScrollDirection.UP and fired is False and 0.49 <= prog <= 0.51

    # Dwell complete at t=0.21 -> fires first scroll UP tick!
    d, fired, prog = logic.update(ux, uy, timestamp=0.21)
    assert d == ScrollDirection.UP and fired is True and prog == 1.0
    assert dispatched == [(ScrollDirection.UP, 120)]

    # Too soon at t=0.25 -> rate-limited
    d, fired, _ = logic.update(ux, uy, timestamp=0.25)
    assert fired is False

    # Next interval at t=0.29 -> fires second tick!
    d, fired, _ = logic.update(ux, uy, timestamp=0.29)
    assert fired is True
    assert len(dispatched) == 2

    # Look away -> immediately stops & resets
    d, fired, prog = logic.update(960, 540, timestamp=0.35)
    assert d == ScrollDirection.NONE and fired is False and prog == 0.0
    assert logic.is_scrolling is False


def test_scroll_widget_disabled_never_triggers():
    """Disabled widget must ignore cursor even when parked directly on ▲."""
    dispatched = []
    logic = FloatingScrollLogic(dispatch_fn=lambda d, delta: dispatched.append((d, delta)) or True)
    logic.enabled = False
    ux = (logic.up_rect[0] + logic.up_rect[2]) // 2
    uy = (logic.up_rect[1] + logic.up_rect[3]) // 2

    d, fired, prog = logic.update(ux, uy, timestamp=0.0)
    assert d == ScrollDirection.NONE and fired is False and prog == 0.0
    assert dispatched == []
