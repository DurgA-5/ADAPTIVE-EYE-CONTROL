"""AdaptiveEye - Module 14: Adaptive Lighting & Contrast Compensation Engine.

Enhances consumer webcam frames under challenging real-world lighting conditions
(low light, nighttime use, harsh backlighting, overexposure, and glasses glare)
using CIELAB luminance analysis, temporally smoothed dynamic gamma correction,
specular glare roll-off, and Contrast-Limited Adaptive Histogram Equalization (CLAHE).
"""

from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import yaml

from app.camera.webcam import CameraConfig, CameraManager
from app.core.logger import get_logger

logger = get_logger("LightingEnhancer")


class LightingCondition(Enum):
    """Classified ambient lighting environment."""

    VERY_DARK = "VERY_DARK"
    LOW_LIGHT = "LOW_LIGHT"
    OPTIMAL = "OPTIMAL"
    BACKLIT = "BACKLIT"
    GLARE = "GLARE"
    OVEREXPOSED = "OVEREXPOSED"


@dataclass
class LightingConfig:
    """Strongly-typed parameters for adaptive lighting and contrast compensation."""

    enable_enhancement: bool = True
    enable_clahe: bool = True
    enable_gamma_correction: bool = True
    enable_glare_suppression: bool = True
    enable_temporal_smoothing: bool = True

    target_brightness: float = 118.0
    very_dark_threshold: float = 45.0
    low_light_threshold: float = 82.0
    high_light_threshold: float = 175.0

    gamma_min: float = 0.55
    gamma_max: float = 1.65
    gamma_smoothing_alpha: float = 0.25

    clahe_clip_limit: float = 2.0
    clahe_max_clip_limit: float = 3.5
    clahe_tile_grid_size: int = 8

    glare_threshold: int = 240
    glare_suppress_strength: float = 0.45
    glare_ratio_alert: float = 0.03
    backlight_std_threshold: float = 65.0
    dark_ratio_backlight: float = 0.25
    bright_ratio_backlight: float = 0.20

    eye_roi_boost: bool = True
    analysis_max_width: int = 320

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "LightingConfig":
        """Load lighting configuration from a YAML file with safe defaults."""
        if not yaml_path.exists():
            logger.warning("Lighting config not found at %s; using defaults.", yaml_path)
            return cls()
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        l_data = data.get("lighting", {})
        return cls(
            enable_enhancement=bool(l_data.get("enable_enhancement", True)),
            enable_clahe=bool(l_data.get("enable_clahe", True)),
            enable_gamma_correction=bool(l_data.get("enable_gamma_correction", True)),
            enable_glare_suppression=bool(l_data.get("enable_glare_suppression", True)),
            enable_temporal_smoothing=bool(l_data.get("enable_temporal_smoothing", True)),
            target_brightness=float(l_data.get("target_brightness", 118.0)),
            very_dark_threshold=float(l_data.get("very_dark_threshold", 45.0)),
            low_light_threshold=float(l_data.get("low_light_threshold", 82.0)),
            high_light_threshold=float(l_data.get("high_light_threshold", 175.0)),
            gamma_min=float(l_data.get("gamma_min", 0.55)),
            gamma_max=float(l_data.get("gamma_max", 1.65)),
            gamma_smoothing_alpha=float(l_data.get("gamma_smoothing_alpha", 0.25)),
            clahe_clip_limit=float(l_data.get("clahe_clip_limit", 2.0)),
            clahe_max_clip_limit=float(l_data.get("clahe_max_clip_limit", 3.5)),
            clahe_tile_grid_size=int(l_data.get("clahe_tile_grid_size", 8)),
            glare_threshold=int(l_data.get("glare_threshold", 240)),
            glare_suppress_strength=float(l_data.get("glare_suppress_strength", 0.45)),
            glare_ratio_alert=float(l_data.get("glare_ratio_alert", 0.03)),
            backlight_std_threshold=float(l_data.get("backlight_std_threshold", 65.0)),
            dark_ratio_backlight=float(l_data.get("dark_ratio_backlight", 0.25)),
            bright_ratio_backlight=float(l_data.get("bright_ratio_backlight", 0.20)),
            eye_roi_boost=bool(l_data.get("eye_roi_boost", True)),
            analysis_max_width=int(l_data.get("analysis_max_width", 320)),
        )


@dataclass
class LightingAnalysis:
    """Real-time photometric metrics extracted from a webcam frame."""

    mean_luminance: float = 0.0
    std_luminance: float = 0.0
    estimated_lux: float = 0.0
    dark_pixel_ratio: float = 0.0
    bright_pixel_ratio: float = 0.0
    glare_pixel_ratio: float = 0.0
    condition: LightingCondition = LightingCondition.OPTIMAL
    is_backlit: bool = False
    has_glare: bool = False
    recommended_gamma: float = 1.0


@dataclass
class LightingResult:
    """Output container returned by AdaptiveLightingEnhancer.enhance()."""

    frame: np.ndarray
    analysis: LightingAnalysis
    applied_gamma: float = 1.0
    applied_clahe_clip: float = 0.0
    enhanced: bool = False
    glare_suppressed: bool = False
    latency_ms: float = 0.0
    status_message: str = "Lighting Optimal"


class AdaptiveLightingEnhancer:
    """Adaptive CIELAB gamma, glare suppression, and CLAHE contrast engine."""

    def __init__(self, config: Optional[LightingConfig] = None) -> None:
        self.config = config or LightingConfig()
        self._smoothed_gamma: Optional[float] = None
        self._gamma_lut_cache: Dict[float, np.ndarray] = {}
        self._clahe_cache: Dict[Tuple[float, int], cv2.CLAHE] = {}
        logger.info(
            "AdaptiveLightingEnhancer initialized (enabled=%s, clahe=%s, gamma=%s, glare=%s)",
            self.config.enable_enhancement,
            self.config.enable_clahe,
            self.config.enable_gamma_correction,
            self.config.enable_glare_suppression,
        )

    def reset(self) -> None:
        """Reset temporal smoothing state."""
        self._smoothed_gamma = None

    @staticmethod
    def _estimate_relative_lux(mean_luminance: float) -> float:
        """Map mean L-channel luminance [0, 255] to an approximate relative lux scale.

        Note: Standard webcams lack calibrated light meters, so this exponential mapping
        provides a consistent relative illumination indicator (~5 lux dark to ~1000 lux bright).
        """
        norm = max(0.0, min(1.0, mean_luminance / 255.0))
        return round(5.0 * (200.0 ** norm), 1)

    def _get_gamma_lut(self, gamma: float) -> np.ndarray:
        """Return a cached 256-entry uint8 gamma lookup table."""
        key = round(float(gamma), 2)
        lut = self._gamma_lut_cache.get(key)
        if lut is None:
            normalized = np.arange(256, dtype=np.float32) / 255.0
            lut = np.clip(np.power(normalized, key) * 255.0, 0.0, 255.0).astype(np.uint8)
            self._gamma_lut_cache[key] = lut
        return lut

    def _get_clahe(self, clip_limit: float, tile_size: Optional[int] = None) -> cv2.CLAHE:
        """Return a cached OpenCV CLAHE operator."""
        grid = max(2, int(tile_size if tile_size is not None else self.config.clahe_tile_grid_size))
        key = (round(float(clip_limit), 1), grid)
        clahe = self._clahe_cache.get(key)
        if clahe is None:
            clahe = cv2.createCLAHE(clipLimit=key[0], tileGridSize=(grid, grid))
            self._clahe_cache[key] = clahe
        return clahe

    def _compute_recommended_gamma(self, mean_luminance: float) -> float:
        """Compute target gamma mapping mean_luminance toward config.target_brightness.

        Using I_out = I_in ^ gamma: gamma < 1 brightens, gamma > 1 darkens.
        """
        safe_lum = float(np.clip(mean_luminance, 5.0, 250.0))
        safe_target = float(np.clip(self.config.target_brightness, 20.0, 235.0))

        # Avoid micro-adjustments within a comfortable deadband around target brightness
        if abs(safe_lum - safe_target) <= 12.0:
            return 1.0

        raw_gamma = math.log(safe_target / 255.0) / math.log(safe_lum / 255.0)
        return float(np.clip(raw_gamma, self.config.gamma_min, self.config.gamma_max))

    def _select_clahe_clip(self, condition: LightingCondition) -> float:
        """Choose CLAHE clip limit dynamically based on lighting severity."""
        base = max(0.5, self.config.clahe_clip_limit)
        peak = max(base, self.config.clahe_max_clip_limit)
        if condition in (LightingCondition.VERY_DARK, LightingCondition.BACKLIT):
            return peak
        if condition == LightingCondition.LOW_LIGHT:
            return round((base + peak) / 2.0, 2)
        if condition == LightingCondition.GLARE:
            return round(min(peak, base * 1.15), 2)
        if condition == LightingCondition.OVEREXPOSED:
            return round(max(1.0, base * 0.8), 2)
        return round(max(1.0, base * 0.7), 2)

    def _suppress_glare(self, l_channel: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Apply soft highlight roll-off to suppress specular glare (e.g., on eyeglasses)."""
        thr = float(np.clip(self.config.glare_threshold, 180, 254))
        strength = float(np.clip(self.config.glare_suppress_strength, 0.0, 1.0))
        if strength <= 0.0:
            return l_channel, False

        mask = l_channel > thr
        if not np.any(mask):
            return l_channel, False

        out = l_channel.astype(np.float32)
        excess = out[mask] - thr
        out[mask] = thr + excess * (1.0 - strength)
        return np.clip(out, 0.0, 255.0).astype(np.uint8), True

    def _analyze_l_channel(self, l_channel: np.ndarray) -> LightingAnalysis:
        """Compute photometric lighting statistics from a LAB L-channel image."""
        h, w = l_channel.shape[:2]
        max_w = max(64, int(self.config.analysis_max_width))
        if w > max_w:
            scale = max_w / float(w)
            sample = cv2.resize(l_channel, (max_w, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        else:
            sample = l_channel

        mean_lum = float(np.mean(sample))
        std_lum = float(np.std(sample))
        dark_ratio = float(np.mean(sample < 55))
        bright_ratio = float(np.mean(sample > 205))
        glare_ratio = float(np.mean(sample >= self.config.glare_threshold))

        is_backlit = (
            std_lum >= self.config.backlight_std_threshold
            and dark_ratio >= self.config.dark_ratio_backlight
            and bright_ratio >= self.config.bright_ratio_backlight
        )
        has_glare = glare_ratio >= self.config.glare_ratio_alert

        if mean_lum <= self.config.very_dark_threshold:
            condition = LightingCondition.VERY_DARK
        elif mean_lum >= self.config.high_light_threshold:
            condition = LightingCondition.OVEREXPOSED
        elif is_backlit:
            condition = LightingCondition.BACKLIT
        elif mean_lum <= self.config.low_light_threshold:
            condition = LightingCondition.LOW_LIGHT
        elif has_glare:
            condition = LightingCondition.GLARE
        else:
            condition = LightingCondition.OPTIMAL

        return LightingAnalysis(
            mean_luminance=round(mean_lum, 2),
            std_luminance=round(std_lum, 2),
            estimated_lux=self._estimate_relative_lux(mean_lum),
            dark_pixel_ratio=round(dark_ratio, 4),
            bright_pixel_ratio=round(bright_ratio, 4),
            glare_pixel_ratio=round(glare_ratio, 4),
            condition=condition,
            is_backlit=is_backlit,
            has_glare=has_glare,
            recommended_gamma=round(self._compute_recommended_gamma(mean_lum), 3),
        )

    def analyze(self, bgr_frame: np.ndarray) -> LightingAnalysis:
        """Analyze lighting quality of a BGR (or grayscale) frame without modifying it."""
        if bgr_frame is None or bgr_frame.size == 0:
            return LightingAnalysis()

        if bgr_frame.ndim == 2:
            l_channel = bgr_frame
        else:
            lab = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2LAB)
            l_channel = lab[:, :, 0]
        return self._analyze_l_channel(l_channel)

    def enhance(self, bgr_frame: np.ndarray) -> LightingResult:
        """Apply adaptive gamma, glare suppression, and CLAHE contrast enhancement."""
        start_time = time.perf_counter()

        if bgr_frame is None or bgr_frame.size == 0:
            return LightingResult(
                frame=bgr_frame,
                analysis=LightingAnalysis(),
                status_message="Empty Frame",
            )

        is_gray = bgr_frame.ndim == 2
        if is_gray:
            l_sample = bgr_frame
        else:
            # Fast downsampled pre-analysis (~0.5 ms vs 16 ms full-res LAB+CLAHE)
            fh, fw = bgr_frame.shape[:2]
            max_w = max(64, int(self.config.analysis_max_width))
            if fw > max_w:
                small_bgr = cv2.resize(
                    bgr_frame, (max_w, max(1, int(fh * (max_w / float(fw))))), interpolation=cv2.INTER_AREA
                )
            else:
                small_bgr = bgr_frame
            l_sample = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]

        analysis = self._analyze_l_channel(l_sample)

        if not self.config.enable_enhancement:
            latency = (time.perf_counter() - start_time) * 1000.0
            return LightingResult(
                frame=bgr_frame,
                analysis=analysis,
                applied_gamma=1.0,
                applied_clahe_clip=0.0,
                enhanced=False,
                glare_suppressed=False,
                latency_ms=round(latency, 2),
                status_message=f"Bypassed ({analysis.condition.value})",
            )

        # Fast-path: when room lighting is already OPTIMAL with no glare and near-neutral gamma,
        # skip expensive full-resolution LAB conversion + CLAHE (saves ~12-15 ms per frame!).
        target_gamma = analysis.recommended_gamma
        if self.config.enable_gamma_correction:
            if self.config.enable_temporal_smoothing and self._smoothed_gamma is not None:
                alpha = float(np.clip(self.config.gamma_smoothing_alpha, 0.05, 1.0))
                applied_gamma_est = (1.0 - alpha) * self._smoothed_gamma + alpha * target_gamma
            else:
                applied_gamma_est = target_gamma
        else:
            applied_gamma_est = 1.0

        if (
            analysis.condition == LightingCondition.OPTIMAL
            and not analysis.has_glare
            and abs(applied_gamma_est - 1.0) < 0.04
        ):
            self._smoothed_gamma = applied_gamma_est
            latency = (time.perf_counter() - start_time) * 1000.0
            return LightingResult(
                frame=bgr_frame,
                analysis=analysis,
                applied_gamma=round(applied_gamma_est, 3),
                applied_clahe_clip=0.0,
                enhanced=False,
                glare_suppressed=False,
                latency_ms=round(latency, 2),
                status_message="OPTIMAL (Fast Pass)",
            )

        if is_gray:
            l_channel = bgr_frame.copy()
            a_channel = None
            b_channel = None
        else:
            lab = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)

        enhanced_flag = False
        glare_suppressed = False
        applied_gamma = 1.0
        applied_clahe_clip = 0.0

        # 1. Dynamic Temporally Smoothed Gamma Correction
        if self.config.enable_gamma_correction:
            target_gamma = analysis.recommended_gamma
            if self.config.enable_temporal_smoothing and self._smoothed_gamma is not None:
                alpha = float(np.clip(self.config.gamma_smoothing_alpha, 0.05, 1.0))
                applied_gamma = (1.0 - alpha) * self._smoothed_gamma + alpha * target_gamma
            else:
                applied_gamma = target_gamma
            self._smoothed_gamma = applied_gamma

            if abs(applied_gamma - 1.0) >= 0.03:
                lut = self._get_gamma_lut(applied_gamma)
                l_channel = cv2.LUT(l_channel, lut)
                enhanced_flag = True

        # 2. Specular Glare Suppression (lamp/screen reflections on glasses)
        if self.config.enable_glare_suppression and analysis.has_glare:
            l_channel, glare_suppressed = self._suppress_glare(l_channel)
            if glare_suppressed:
                enhanced_flag = True

        # 3. Contrast-Limited Adaptive Histogram Equalization (CLAHE) on L-channel
        if self.config.enable_clahe:
            applied_clahe_clip = self._select_clahe_clip(analysis.condition)
            clahe = self._get_clahe(applied_clahe_clip)
            l_channel = clahe.apply(l_channel)
            enhanced_flag = True

        if enhanced_flag:
            if is_gray:
                output = l_channel
            else:
                merged = cv2.merge((l_channel, a_channel, b_channel))
                output = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        else:
            output = bgr_frame

        latency = (time.perf_counter() - start_time) * 1000.0
        status_parts = [analysis.condition.value]
        if abs(applied_gamma - 1.0) >= 0.03:
            status_parts.append(f"g={applied_gamma:.2f}")
        if glare_suppressed:
            status_parts.append("GLARE-SUPP")
        if applied_clahe_clip > 0.0:
            status_parts.append(f"CLAHE={applied_clahe_clip:.1f}")

        return LightingResult(
            frame=output,
            analysis=analysis,
            applied_gamma=round(applied_gamma, 3),
            applied_clahe_clip=round(applied_clahe_clip, 2),
            enhanced=enhanced_flag,
            glare_suppressed=glare_suppressed,
            latency_ms=round(latency, 2),
            status_message=" | ".join(status_parts),
        )

    def enhance_eye_roi(
        self,
        bgr_frame: np.ndarray,
        bbox_px: Tuple[int, int, int, int],
        clip_limit: Optional[float] = None,
    ) -> np.ndarray:
        """Apply targeted high-contrast CLAHE inside an eye bounding box (x, y, w, h)."""
        if bgr_frame is None or bgr_frame.size == 0 or not self.config.eye_roi_boost:
            return bgr_frame

        h, w = bgr_frame.shape[:2]
        x, y, bw, bh = bbox_px
        x0 = max(0, int(x))
        y0 = max(0, int(y))
        x1 = min(w, int(x + bw))
        y1 = min(h, int(y + bh))
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            return bgr_frame

        output = bgr_frame.copy()
        roi = output[y0:y1, x0:x1]
        clip = float(clip_limit) if clip_limit is not None else self.config.clahe_max_clip_limit
        clahe = self._get_clahe(clip, tile_size=4)

        if roi.ndim == 2:
            output[y0:y1, x0:x1] = clahe.apply(roi)
        else:
            lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_ch = clahe.apply(l_ch)
            output[y0:y1, x0:x1] = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        return output

    @staticmethod
    def draw_lighting_hud(
        canvas: np.ndarray,
        result: LightingResult,
        position: Tuple[int, int] = (12, 74),
    ) -> np.ndarray:
        """Render a compact lighting telemetry badge onto a video frame."""
        if canvas is None or canvas.size == 0:
            return canvas

        cond = result.analysis.condition
        color_map = {
            LightingCondition.OPTIMAL: (0, 230, 110),
            LightingCondition.LOW_LIGHT: (0, 200, 255),
            LightingCondition.VERY_DARK: (0, 90, 255),
            LightingCondition.BACKLIT: (0, 165, 255),
            LightingCondition.GLARE: (255, 200, 0),
            LightingCondition.OVEREXPOSED: (60, 120, 255),
        }
        badge_color = color_map.get(cond, (200, 200, 200))
        x, y = position
        text = (
            f"Light: {cond.value} | L:{result.analysis.mean_luminance:.0f} "
            f"~{result.analysis.estimated_lux:.0f}lx | g:{result.applied_gamma:.2f}"
        )
        if result.glare_suppressed:
            text += " [GLARE FIX]"

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(canvas, (x - 4, y - th - 5), (x + tw + 6, y + 5), (18, 18, 22), -1)
        cv2.rectangle(canvas, (x - 4, y - th - 5), (x + tw + 6, y + 5), badge_color, 1)
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, badge_color, 1, cv2.LINE_AA)
        return canvas


def run_lighting_preview_live() -> None:
    """Launch standalone split-screen preview comparing raw vs adaptively enhanced video."""
    cfg_path = Path("config/lighting_config.yaml")
    enhancer = AdaptiveLightingEnhancer(LightingConfig.from_yaml(cfg_path))
    cam = CameraManager(CameraConfig(width=1280, height=720, mirror=True))

    window_name = "AdaptiveEye - Module 14: Adaptive Lighting & Contrast"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 360)

    print("\n=================================================================")
    print("   AdaptiveEye Module 14: Adaptive Lighting & Contrast Preview")
    print("=================================================================")
    print("Controls:")
    print("  [L] - Toggle enhancement ON / OFF")
    print("  [Q] or [ESC] - Exit preview")
    print("=================================================================\n")

    try:
        cam.start()
        for frame in cam.stream():
            res = enhancer.enhance(frame)
            h, w = frame.shape[:2]

            # Side-by-side comparison (scaled to fit 1280x360)
            left = cv2.resize(frame, (w // 2, h // 2))
            right = cv2.resize(res.frame, (w // 2, h // 2))

            cv2.putText(left, "ORIGINAL", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 255), 2, cv2.LINE_AA)
            label = "ENHANCED (ACTIVE)" if res.enhanced else "ENHANCED (OFF)"
            cv2.putText(right, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 130), 2, cv2.LINE_AA)
            right = enhancer.draw_lighting_hud(right, res, position=(12, 58))

            combined = np.hstack((left, right))
            cv2.imshow(window_name, combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("l"), ord("L")):
                enhancer.config.enable_enhancement = not enhancer.config.enable_enhancement
                state = "ENABLED" if enhancer.config.enable_enhancement else "DISABLED"
                print(f"[LightingEnhancer] Enhancement {state}")
    finally:
        cam.stop()
        cv2.destroyAllWindows()
