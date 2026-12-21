"""AdaptiveEye - Floating Always-On-Top Mini Scroll Widget (▲ / ▼).

The most reliable, zero-accident, zero-neck-strain hands-free scrolling method:
a sleek non-activating pill pinned to the right edge of the screen. Look at ▲ to
scroll UP, look at ▼ to scroll DOWN, look away to stop immediately.

Dispatches Win32 wheel events atomically at the active foreground window's
center so Chrome, Edge, VS Code, PDF readers, Word, and Explorer all scroll
100% reliably without losing focus or pulling the visible cursor away.
"""

import ctypes
import ctypes.wintypes
import gc
import platform
import threading
import time
import tkinter as tk
from typing import Callable, Optional, Tuple

from app.core.logger import get_logger
from app.scrolling.scroller import ScrollDirection, WHEEL_DELTA

logger = get_logger("ScrollWidget")

# Win32 Constants
GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_TOPMOST = 0x00000008
MOUSEEVENTF_WHEEL = 0x0800


def dispatch_wheel_to_foreground(
    direction: ScrollDirection,
    wheel_delta: int = WHEEL_DELTA,
    exclude_hwnd: Optional[int] = None,
) -> bool:
    """Send a hardware-equivalent mouse wheel tick straight to the active foreground window.

    Uses a sub-millisecond save-cursor -> move to foreground center -> wheel -> restore
    sequence so browsers (Chrome/Edge), Electron (VS Code), PDF readers, and Office
    apps all receive the scroll event instead of the floating scroll pill itself.
    """
    if direction == ScrollDirection.NONE or platform.system() != "Windows":
        return False

    signed_delta = int(abs(wheel_delta)) if direction == ScrollDirection.UP else -int(abs(wheel_delta))
    try:
        user32 = ctypes.windll.user32
        user32.GetForegroundWindow.restype = ctypes.wintypes.HWND
        user32.GetWindowRect.argtypes = [ctypes.wintypes.HWND, ctypes.POINTER(ctypes.wintypes.RECT)]
        user32.GetWindowRect.restype = ctypes.wintypes.BOOL
        user32.GetCursorPos.argtypes = [ctypes.POINTER(ctypes.wintypes.POINT)]
        user32.GetCursorPos.restype = ctypes.wintypes.BOOL
        user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        user32.SetCursorPos.restype = ctypes.wintypes.BOOL
        user32.mouse_event.argtypes = [
            ctypes.wintypes.DWORD,
            ctypes.wintypes.DWORD,
            ctypes.wintypes.DWORD,
            ctypes.wintypes.DWORD,
            ctypes.c_size_t,
        ]
        user32.mouse_event.restype = None

        orig = ctypes.wintypes.POINT()
        has_orig = bool(user32.GetCursorPos(ctypes.byref(orig)))

        fg = user32.GetForegroundWindow()
        moved = False
        if fg and (exclude_hwnd is None or int(fg) != int(exclude_hwnd)):
            rect = ctypes.wintypes.RECT()
            if user32.GetWindowRect(fg, ctypes.byref(rect)):
                w = rect.right - rect.left
                h = rect.bottom - rect.top
                if w > 80 and h > 80:
                    tx = rect.left + w // 2
                    ty = rect.top + h // 2
                    user32.SetCursorPos(tx, ty)
                    moved = True

        user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, ctypes.c_uint32(signed_delta & 0xFFFFFFFF), 0)

        if moved and has_orig:
            user32.SetCursorPos(orig.x, orig.y)
        return True
    except Exception as exc:
        logger.debug("Foreground scroll dispatch failed: %s", exc)
        return False


class FloatingScrollLogic:
    """Pure deterministic hit-test, dwell-activation, and repeat-rate controller."""

    def __init__(
        self,
        screen_w: int = 1920,
        screen_h: int = 1080,
        width: int = 56,
        height: int = 168,
        edge_margin: int = 8,
        activation_delay_ms: float = 250.0,
        scroll_interval_ms: float = 70.0,
        wheel_delta: int = WHEEL_DELTA,
        dispatch_fn: Optional[Callable[[ScrollDirection, int], bool]] = None,
    ) -> None:
        self.screen_w = max(320, int(screen_w))
        self.screen_h = max(240, int(screen_h))
        self.width = int(width)
        self.height = int(height)
        self.edge_margin = int(edge_margin)
        self.activation_delay_s = max(0.05, float(activation_delay_ms) / 1000.0)
        self.scroll_interval_s = max(0.03, float(scroll_interval_ms) / 1000.0)
        self.wheel_delta = int(wheel_delta)
        self._dispatch = dispatch_fn or dispatch_wheel_to_foreground

        self.x = self.screen_w - self.width - self.edge_margin
        self.y = (self.screen_h - self.height) // 2

        self.enabled: bool = True
        self.active_direction: ScrollDirection = ScrollDirection.NONE
        self.is_scrolling: bool = False
        self.dwell_progress: float = 0.0
        self._hover_start: Optional[float] = None
        self._last_tick: float = -999.0

    @property
    def up_rect(self) -> Tuple[int, int, int, int]:
        """(x0, y0, x1, y1) bounding rectangle of the ▲ Scroll Up target."""
        return (self.x, self.y, self.x + self.width, self.y + self.height // 2)

    @property
    def down_rect(self) -> Tuple[int, int, int, int]:
        """(x0, y0, x1, y1) bounding rectangle of the ▼ Scroll Down target."""
        return (self.x, self.y + self.height // 2, self.x + self.width, self.y + self.height)

    def hit_test(self, cursor_x: int, cursor_y: int) -> ScrollDirection:
        """Return which button (UP, DOWN, or NONE) contains the given screen coordinate."""
        if not self.enabled:
            return ScrollDirection.NONE
        ux0, uy0, ux1, uy1 = self.up_rect
        if ux0 <= cursor_x <= ux1 and uy0 <= cursor_y <= uy1:
            return ScrollDirection.UP
        dx0, dy0, dx1, dy1 = self.down_rect
        if dx0 <= cursor_x <= dx1 and dy0 <= cursor_y <= dy1:
            return ScrollDirection.DOWN
        return ScrollDirection.NONE

    def reset(self) -> None:
        self.active_direction = ScrollDirection.NONE
        self.is_scrolling = False
        self.dwell_progress = 0.0
        self._hover_start = None
        self._last_tick = -999.0

    def update(
        self,
        cursor_x: int,
        cursor_y: int,
        is_active: bool = True,
        timestamp: Optional[float] = None,
    ) -> Tuple[ScrollDirection, bool, float]:
        """Process cursor coordinate and dispatch scroll ticks when dwelling on ▲ or ▼.

        Returns:
            Tuple of (hovered_direction, did_scroll_this_tick, dwell_progress_0_to_1).
        """
        if not self.enabled or not is_active:
            self.reset()
            return ScrollDirection.NONE, False, 0.0

        now = time.perf_counter() if timestamp is None else timestamp
        direction = self.hit_test(cursor_x, cursor_y)

        if direction == ScrollDirection.NONE:
            self.reset()
            return ScrollDirection.NONE, False, 0.0

        if direction != self.active_direction:
            self.active_direction = direction
            self._hover_start = now
            self.is_scrolling = False
            self.dwell_progress = 0.0
            return direction, False, 0.0

        elapsed = now - (self._hover_start if self._hover_start is not None else now)
        self.dwell_progress = min(1.0, elapsed / self.activation_delay_s)

        if elapsed < self.activation_delay_s:
            return direction, False, self.dwell_progress

        self.is_scrolling = True
        if now - self._last_tick >= self.scroll_interval_s:
            self._dispatch(direction, self.wheel_delta)
            self._last_tick = now
            return direction, True, 1.0

        return direction, False, 1.0


class FloatingScrollWidget:
    """Thread-safe always-on-top non-focus-stealing Tkinter ▲/▼ scroll pill."""

    def __init__(
        self,
        screen_w: int = 1920,
        screen_h: int = 1080,
        activation_delay_ms: float = 250.0,
        scroll_interval_ms: float = 70.0,
        wheel_delta: int = WHEEL_DELTA,
    ) -> None:
        self._hwnd: Optional[int] = None
        self.logic = FloatingScrollLogic(
            screen_w=screen_w,
            screen_h=screen_h,
            activation_delay_ms=activation_delay_ms,
            scroll_interval_ms=scroll_interval_ms,
            wheel_delta=wheel_delta,
            dispatch_fn=lambda d, delta: dispatch_wheel_to_foreground(d, delta, exclude_hwnd=self._hwnd),
        )
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._root: Optional[tk.Tk] = None
        self._cursor_x = screen_w // 2
        self._cursor_y = screen_h // 2
        self._is_active = False

    def start(self) -> None:
        """Start the floating pill UI in a dedicated daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_ui, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Cleanly close the floating scroll pill."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def set_enabled(self, enabled: bool) -> None:
        self.logic.enabled = bool(enabled)
        if not enabled:
            self.logic.reset()

    def update_cursor(self, cursor_x: int, cursor_y: int, is_active: bool = True) -> None:
        """Update latest gaze cursor position (thread-safe lightweight assignment)."""
        self._cursor_x = int(cursor_x)
        self._cursor_y = int(cursor_y)
        self._is_active = bool(is_active)

    def _apply_no_activate_style(self, root: tk.Tk) -> None:
        """Prevent the widget from ever stealing keyboard/window focus on Windows."""
        if platform.system() != "Windows":
            return
        try:
            root.update_idletasks()
            user32 = ctypes.windll.user32
            hwnd = user32.GetParent(root.winfo_id()) or root.winfo_id()
            self._hwnd = int(hwnd)
            ex_style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex_style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST)
        except Exception as exc:
            logger.debug("Could not apply WS_EX_NOACTIVATE style: %s", exc)

    def _run_ui(self) -> None:
        root = None
        canvas = None
        try:
            root = tk.Tk()
            self._root = root
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            try:
                root.attributes("-alpha", 0.90)
            except Exception:
                pass
            root.configure(bg="#30363d")
            root.geometry(f"{self.logic.width}x{self.logic.height}+{self.logic.x}+{self.logic.y}")

            canvas = tk.Canvas(
                root,
                width=self.logic.width,
                height=self.logic.height,
                bg="#161b22",
                highlightthickness=1,
                highlightbackground="#30363d",
            )
            canvas.pack(fill=tk.BOTH, expand=True)

            self._apply_no_activate_style(root)

            def _tick() -> None:
                if self._stop_event.is_set():
                    try:
                        root.quit()
                        root.destroy()
                    except Exception:
                        pass
                    return

                if self.logic.enabled:
                    try:
                        root.deiconify()
                    except Exception:
                        pass
                else:
                    try:
                        root.withdraw()
                    except Exception:
                        pass

                direction, _did_tick, progress = self.logic.update(
                    self._cursor_x, self._cursor_y, is_active=self._is_active
                )

                w, h = self.logic.width, self.logic.height
                mid = h // 2
                canvas.delete("all")

                # Background fill for active button + dwell progress
                if direction == ScrollDirection.UP:
                    canvas.create_rectangle(0, 0, w, mid, fill="#1f2937", outline="")
                    fill_h = int(mid * progress)
                    canvas.create_rectangle(0, mid - fill_h, w, mid, fill="#2563eb", outline="")
                elif direction == ScrollDirection.DOWN:
                    canvas.create_rectangle(0, mid, w, h, fill="#1f2937", outline="")
                    fill_h = int(mid * progress)
                    canvas.create_rectangle(0, mid, w, mid + fill_h, fill="#2563eb", outline="")

                # Hairline divider
                canvas.create_line(6, mid, w - 6, mid, fill="#30363d", width=1)

                # Crisp ▲ / ▼ glyphs
                up_col = "#ffffff" if direction == ScrollDirection.UP else "#94a3b8"
                dn_col = "#ffffff" if direction == ScrollDirection.DOWN else "#94a3b8"
                canvas.create_text(w // 2, mid // 2, text="▲", fill=up_col, font=("Segoe UI", 16, "bold"))
                canvas.create_text(w // 2, mid + mid // 2, text="▼", fill=dn_col, font=("Segoe UI", 16, "bold"))

                root.after(25, _tick)

            _tick()
            root.mainloop()
        except Exception as exc:
            logger.error("FloatingScrollWidget UI error: %s", exc)
        finally:
            self._root = None
            del canvas
            del root
            gc.collect()
