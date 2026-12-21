"""AdaptiveEye - Strict Startup Biometric Verification Gate.

Blocks OS cursor control strictly until the enrolled authorized user passes
consecutive ArcFace verification checks. Displays a clean, minimal dark UI
with zero noisy face markings on the frontend.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from app.camera.webcam import CameraConfig, CameraManager
from app.core.logger import get_logger
from app.face_detection.detector import FaceDetector, FaceDetectorConfig
from app.face_verification.verifier import FaceVerifier
from app.gui.widgets import (
    ACCENT,
    BG_CARD,
    BG_INPUT,
    BG_ROOT,
    BORDER,
    DANGER,
    FG_MUTED,
    FG_TEXT,
    SUCCESS,
    WARNING,
    ask_pin_dialog,
    make_button,
    make_card,
)
from app.launcher.app_config import AppConfig

logger = get_logger("AuthGate")


class GateStatus(Enum):
    """States of the startup verification gate."""

    WAITING = "WAITING"
    VERIFYING = "VERIFYING"
    DENIED = "DENIED"
    UNLOCKED = "UNLOCKED"


@dataclass
class GateUpdate:
    """Result of processing a single verification frame."""

    status: GateStatus
    similarity: float
    streak: int
    required_frames: int
    message: str


class VerificationGateState:
    """Pure state machine requiring N consecutive authorized matches before unlock."""

    def __init__(self, required_frames: int = 5) -> None:
        self.required_frames = max(1, int(required_frames))
        self.streak: int = 0
        self.status: GateStatus = GateStatus.WAITING
        self.last_similarity: float = 0.0

    def reset(self) -> None:
        self.streak = 0
        self.status = GateStatus.WAITING
        self.last_similarity = 0.0

    def update(self, has_face: bool, is_authorized: bool, similarity: float) -> GateUpdate:
        """Advance gate state from one verification observation."""
        self.last_similarity = float(similarity)

        if not has_face:
            self.streak = 0
            self.status = GateStatus.WAITING
            return GateUpdate(
                status=self.status,
                similarity=0.0,
                streak=0,
                required_frames=self.required_frames,
                message="Look at the camera to unlock AdaptiveEye",
            )

        if is_authorized:
            self.streak += 1
            if self.streak >= self.required_frames:
                self.status = GateStatus.UNLOCKED
                return GateUpdate(
                    status=self.status,
                    similarity=self.last_similarity,
                    streak=self.streak,
                    required_frames=self.required_frames,
                    message="Verified — launching eye cursor control...",
                )
            self.status = GateStatus.VERIFYING
            return GateUpdate(
                status=self.status,
                similarity=self.last_similarity,
                streak=self.streak,
                required_frames=self.required_frames,
                message=f"Verifying identity ({self.streak}/{self.required_frames})...",
            )

        self.streak = 0
        self.status = GateStatus.DENIED
        return GateUpdate(
            status=self.status,
            similarity=self.last_similarity,
            streak=0,
            required_frames=self.required_frames,
            message="Access locked — authorized user not recognized",
        )


class VerificationGateWindow:
    """Clean, minimal biometric lock screen before starting eye mouse control."""

    def __init__(
        self,
        root: tk.Tk,
        app_config: Optional[AppConfig] = None,
        auto_start_camera: bool = True,
    ) -> None:
        self.root = root
        self.app_cfg = app_config or AppConfig.from_yaml()
        self.gate_state = VerificationGateState(required_frames=self.app_cfg.verification_required_frames)
        self.outcome: str = "closed"  # "unlocked" | "developer" | "settings" | "closed"
        self._running = False
        self._frame_idx = 0
        self._photo_ref: Optional[ImageTk.PhotoImage] = None

        self.cam: Optional[CameraManager] = None
        self.detector: Optional[FaceDetector] = None
        self.verifier: Optional[FaceVerifier] = None
        self.lighting = None

        self.root.title("AdaptiveEye — Verification Required")
        self.root.geometry("620x560")
        self.root.resizable(False, False)
        self.root.configure(bg=BG_ROOT)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()

        if auto_start_camera:
            self._start_pipeline()

    def _build_ui(self) -> None:
        card = make_card(self.root, padx=24, pady=20)
        card.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        tk.Label(card, text="AdaptiveEye", bg=BG_CARD, fg=ACCENT, font=("Segoe UI", 16, "bold")).pack(anchor=tk.W)
        tk.Label(
            card,
            text="Verify the authorized user to enable eye cursor control.",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor=tk.W, pady=(2, 12))

        # Clean unmarked webcam preview container
        self.preview_frame = tk.Frame(card, bg=BG_INPUT, width=528, height=297, highlightbackground=BORDER, highlightthickness=1)
        self.preview_frame.pack()
        self.preview_frame.pack_propagate(False)
        self.lbl_video = tk.Label(self.preview_frame, text="Starting camera...", bg=BG_INPUT, fg=FG_MUTED, font=("Segoe UI", 9))
        self.lbl_video.pack(fill=tk.BOTH, expand=True)

        # Status & slim confidence progress bar
        self.lbl_status = tk.Label(
            card, text="Look at the camera to unlock AdaptiveEye",
            bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 10, "bold"),
        )
        self.lbl_status.pack(pady=(14, 6))

        self.bar_canvas = tk.Canvas(card, height=8, bg=BG_INPUT, highlightthickness=0, width=528)
        self.bar_canvas.pack()
        self.lbl_sim = tk.Label(card, text="Match confidence: —", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8))
        self.lbl_sim.pack(pady=(4, 14))

        # Footer subtle helper actions
        footer = tk.Frame(card, bg=BG_CARD)
        footer.pack(fill=tk.X, side=tk.BOTTOM)
        make_button(footer, "Helper / Settings", self._open_settings, variant="ghost", pady=4).pack(side=tk.LEFT)
        make_button(footer, "Developer Results", self._open_developer, variant="ghost", pady=4).pack(side=tk.LEFT, padx=(6, 0))
        make_button(footer, "Exit", self._on_close, variant="secondary", pady=4).pack(side=tk.RIGHT)

    def _draw_progress(self, ratio: float, color: str) -> None:
        self.bar_canvas.delete("all")
        w = 528
        fill_w = int(w * max(0.0, min(1.0, ratio)))
        self.bar_canvas.create_rectangle(0, 0, w, 8, fill=BG_INPUT, outline="")
        if fill_w > 0:
            self.bar_canvas.create_rectangle(0, 0, fill_w, 8, fill=color, outline="")

    def _start_pipeline(self) -> None:
        try:
            self.verifier = FaceVerifier()
            if not self.verifier.is_enrolled:
                self.lbl_status.configure(text="No authorized user enrolled yet", fg=WARNING)
                self.lbl_video.configure(text="Open Helper / Settings to enroll the authorized user.")
                return

            self.detector = FaceDetector(FaceDetectorConfig(max_num_faces=3, min_detection_confidence=0.60, allow_multiple_faces=True))
            self.cam = CameraManager(CameraConfig(width=1280, height=720, mirror=True))
            try:
                from app.lighting.enhancer import AdaptiveLightingEnhancer, LightingConfig
                self.lighting = AdaptiveLightingEnhancer(LightingConfig.from_yaml(Path("config/lighting_config.yaml")))
            except Exception:
                self.lighting = None

            self.cam.start()
            self._running = True
            self._tick()
        except Exception as exc:
            logger.error("Verification gate failed to start camera: %s", exc)
            self.lbl_status.configure(text=f"Camera unavailable: {exc}", fg=DANGER)

    def _tick(self) -> None:
        if not self._running or self.cam is None or self.detector is None or self.verifier is None:
            return

        ok, frame = self.cam.read_frame()
        if ok and frame is not None:
            self._frame_idx += 1
            proc = self.lighting.enhance(frame).frame if self.lighting is not None else frame

            # Clean unmarked camera preview (zero debug boxes/mesh on frontend!)
            rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
            small = cv2.resize(rgb, (528, 297), interpolation=cv2.INTER_AREA)
            self._photo_ref = ImageTk.PhotoImage(Image.fromarray(small))
            self.lbl_video.configure(image=self._photo_ref, text="")

            # Run ArcFace verification every 4 frames in the background
            if self._frame_idx % 4 == 0:
                det_res = self.detector.detect(proc)
                if det_res.count > 0 and self.verifier._template is not None:
                    best_face = None
                    best_sim = -1.0
                    for face in det_res.faces:
                        try:
                            aligned = self.verifier.extractor.align_face(proc, face.bbox, face.landmarks)
                            emb = self.verifier.extractor.extract_embedding(aligned)
                            sim = float(self.verifier.extractor.compute_similarity(emb, self.verifier._template))
                            if sim > best_sim:
                                best_sim = sim
                                best_face = face
                        except Exception:
                            pass

                    if best_face is not None:
                        ver_res = self.verifier.verify(proc, best_face)
                        upd = self.gate_state.update(True, ver_res.is_authorized, max(0.0, best_sim))
                    else:
                        upd = self.gate_state.update(False, False, 0.0)
                else:
                    upd = self.gate_state.update(False, False, 0.0)

                col = {
                    GateStatus.WAITING: FG_MUTED,
                    GateStatus.VERIFYING: ACCENT,
                    GateStatus.DENIED: DANGER,
                    GateStatus.UNLOCKED: SUCCESS,
                }[upd.status]
                self.lbl_status.configure(text=upd.message, fg=col)
                ratio = upd.streak / max(1, upd.required_frames) if upd.status != GateStatus.DENIED else 1.0
                self._draw_progress(ratio, col)
                self.lbl_sim.configure(
                    text=f"Match confidence: {upd.similarity:.0%}" if upd.similarity > 0 else "Match confidence: —"
                )

                if upd.status == GateStatus.UNLOCKED:
                    self.outcome = "unlocked"
                    self._shutdown_resources()
                    self.root.after(400, self.root.destroy)
                    return

        self.root.after(30, self._tick)

    def _open_settings(self) -> None:
        if not ask_pin_dialog(self.root, self.app_cfg, "Helper Access"):
            return
        self.outcome = "settings"
        self._shutdown_resources()
        self.root.destroy()

    def _open_developer(self) -> None:
        if not ask_pin_dialog(self.root, self.app_cfg, "Developer Dashboard Access"):
            return
        self.outcome = "developer"
        self._shutdown_resources()
        self.root.destroy()

    def _shutdown_resources(self) -> None:
        self._running = False
        if self.cam is not None:
            try:
                self.cam.stop()
            except Exception:
                pass
            self.cam = None
        if self.detector is not None:
            try:
                self.detector.close()
            except Exception:
                pass
            self.detector = None

    def _on_close(self) -> None:
        self.outcome = "closed"
        self._shutdown_resources()
        self.root.destroy()


def run_verification_gate() -> str:
    """Launch the strict startup verification gate; transitions automatically upon unlock."""
    app_cfg = AppConfig.from_yaml()
    root = tk.Tk()
    win = VerificationGateWindow(root, app_config=app_cfg)
    root.mainloop()

    if win.outcome == "unlocked":
        from app.cursor_control.controller import run_os_cursor_control_live
        run_os_cursor_control_live()
    elif win.outcome == "settings":
        from app.gui.control_center import run_gui_control_center
        run_gui_control_center()
    elif win.outcome == "developer":
        from app.gui.developer_dashboard import run_developer_dashboard
        run_developer_dashboard()

    return win.outcome
