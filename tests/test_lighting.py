"""Module 14 Adaptive Lighting & Contrast Compensation Unit Tests."""

from pathlib import Path
import numpy as np
import pytest

from app.lighting.enhancer import (
    AdaptiveLightingEnhancer,
    LightingCondition,
    LightingConfig,
)


def test_lighting_config_defaults():
    """Verify default LightingConfig values."""
    cfg = LightingConfig()
    assert cfg.enable_enhancement is True
    assert cfg.enable_clahe is True
    assert cfg.enable_gamma_correction is True
    assert cfg.enable_glare_suppression is True
    assert cfg.enable_temporal_smoothing is True
    assert cfg.gamma_min < 1.0 < cfg.gamma_max
    assert cfg.clahe_max_clip_limit >= cfg.clahe_clip_limit


def test_lighting_config_from_yaml(tmp_path: Path):
    """Verify loading LightingConfig from custom YAML."""
    yaml_content = """
lighting:
  enable_enhancement: true
  enable_clahe: false
  target_brightness: 130.0
  very_dark_threshold: 40.0
  low_light_threshold: 75.0
  high_light_threshold: 185.0
  gamma_min: 0.50
  gamma_max: 1.80
  clahe_clip_limit: 2.5
  clahe_max_clip_limit: 4.0
  clahe_tile_grid_size: 6
  glare_threshold: 235
  glare_suppress_strength: 0.60
"""
    cfg_file = tmp_path / "custom_lighting.yaml"
    cfg_file.write_text(yaml_content, encoding="utf-8")

    cfg = LightingConfig.from_yaml(cfg_file)
    assert cfg.enable_clahe is False
    assert cfg.target_brightness == 130.0
    assert cfg.very_dark_threshold == 40.0
    assert cfg.gamma_min == 0.50
    assert cfg.gamma_max == 1.80
    assert cfg.clahe_tile_grid_size == 6
    assert cfg.glare_suppress_strength == 0.60


def test_lighting_config_missing_yaml_falls_back(tmp_path: Path):
    """Missing YAML file should safely return default configuration."""
    cfg = LightingConfig.from_yaml(tmp_path / "does_not_exist.yaml")
    assert cfg.enable_enhancement is True
    assert cfg.target_brightness == 118.0


def test_empty_frame_handling():
    """Enhancer should handle empty frames cleanly without crashing."""
    enhancer = AdaptiveLightingEnhancer()
    empty = np.array([], dtype=np.uint8)
    res = enhancer.enhance(empty)
    assert res.enhanced is False
    assert res.status_message == "Empty Frame"
    assert res.analysis.mean_luminance == 0.0


def test_very_dark_frame_detection_and_brightening():
    """Very dark frames should be classified accurately and brightened."""
    enhancer = AdaptiveLightingEnhancer(LightingConfig(enable_temporal_smoothing=False))
    dark_frame = np.full((240, 320, 3), 20, dtype=np.uint8)

    res = enhancer.enhance(dark_frame)
    assert res.enhanced is True
    assert res.analysis.condition == LightingCondition.VERY_DARK
    assert res.applied_gamma < 1.0
    assert res.frame.shape == dark_frame.shape
    assert res.frame.dtype == np.uint8
    assert float(np.mean(res.frame)) > float(np.mean(dark_frame))


def test_low_light_frame_detection():
    """Dim frames should classify as LOW_LIGHT and receive moderate brightening."""
    enhancer = AdaptiveLightingEnhancer(LightingConfig(enable_temporal_smoothing=False))
    # BGR value ~60 corresponds to LAB L-channel around 60-65
    low_frame = np.full((240, 320, 3), 60, dtype=np.uint8)

    res = enhancer.enhance(low_frame)
    assert res.analysis.condition == LightingCondition.LOW_LIGHT
    assert res.applied_gamma < 1.0
    assert float(np.mean(res.frame)) > float(np.mean(low_frame))


def test_overexposed_frame_detection_and_darkening():
    """Overexposed frames should classify as OVEREXPOSED and be darkened."""
    enhancer = AdaptiveLightingEnhancer(LightingConfig(enable_temporal_smoothing=False))
    bright_frame = np.full((240, 320, 3), 215, dtype=np.uint8)

    res = enhancer.enhance(bright_frame)
    assert res.enhanced is True
    assert res.analysis.condition == LightingCondition.OVEREXPOSED
    assert res.applied_gamma > 1.0
    assert float(np.mean(res.frame)) < float(np.mean(bright_frame))


def test_optimal_frame_neutral_gamma():
    """Well-lit frame near target brightness should keep gamma close to 1.0."""
    enhancer = AdaptiveLightingEnhancer(LightingConfig(enable_temporal_smoothing=False))
    # Neutral mid-gray near LAB L=118
    optimal_frame = np.full((240, 320, 3), 112, dtype=np.uint8)

    res = enhancer.enhance(optimal_frame)
    assert res.analysis.condition == LightingCondition.OPTIMAL
    assert res.applied_gamma == pytest.approx(1.0, abs=0.05)


def test_glare_detection_and_suppression():
    """Frames with saturated specular highlights should flag GLARE and soften peaks."""
    cfg = LightingConfig(
        enable_temporal_smoothing=False,
        enable_clahe=False,
        enable_gamma_correction=False,
        enable_glare_suppression=True,
        glare_threshold=240,
        glare_suppress_strength=0.60,
        glare_ratio_alert=0.03,
    )
    enhancer = AdaptiveLightingEnhancer(cfg)
    frame = np.full((200, 200, 3), 112, dtype=np.uint8)
    # Paint a bright specular glare patch covering > 3% of the frame
    frame[20:70, 20:70] = 255

    res = enhancer.enhance(frame)
    assert res.analysis.has_glare is True
    assert res.analysis.condition == LightingCondition.GLARE
    assert res.glare_suppressed is True
    assert res.enhanced is True
    # Peak glare intensity must be reduced
    assert float(np.mean(res.frame[20:70, 20:70])) < float(np.mean(frame[20:70, 20:70]))


def test_backlit_detection():
    """High-contrast bimodal frame should be classified as BACKLIT."""
    enhancer = AdaptiveLightingEnhancer(LightingConfig(enable_temporal_smoothing=False))
    frame = np.full((200, 200, 3), 115, dtype=np.uint8)
    # Bright window behind user + dark foreground shadows
    frame[:, :80] = 235
    frame[:, 80:160] = 15

    analysis = enhancer.analyze(frame)
    assert analysis.is_backlit is True
    assert analysis.condition == LightingCondition.BACKLIT


def test_temporal_gamma_smoothing_and_reset():
    """Temporal smoothing should ramp gamma gradually and reset cleanly."""
    cfg = LightingConfig(enable_temporal_smoothing=True, gamma_smoothing_alpha=0.25)
    enhancer = AdaptiveLightingEnhancer(cfg)

    optimal = np.full((120, 160, 3), 112, dtype=np.uint8)
    dark = np.full((120, 160, 3), 20, dtype=np.uint8)

    r1 = enhancer.enhance(optimal)
    assert r1.applied_gamma == pytest.approx(1.0, abs=0.05)

    r2 = enhancer.enhance(dark)
    # Smoothed gamma should move only partway toward dark gamma_min (0.55)
    assert 0.65 < r2.applied_gamma < 1.0

    r3 = enhancer.enhance(dark)
    assert r3.applied_gamma < r2.applied_gamma

    enhancer.reset()
    r4 = enhancer.enhance(dark)
    assert r4.applied_gamma == pytest.approx(cfg.gamma_min, abs=0.05)


def test_disabled_enhancement_passthrough():
    """Disabling enhancement should return original pixel values untouched."""
    cfg = LightingConfig(enable_enhancement=False)
    enhancer = AdaptiveLightingEnhancer(cfg)
    frame = np.full((120, 160, 3), 25, dtype=np.uint8)

    res = enhancer.enhance(frame)
    assert res.enhanced is False
    assert np.array_equal(res.frame, frame)
    assert "Bypassed" in res.status_message


def test_enhance_eye_roi_boosts_contrast_and_clamps_bounds():
    """Targeted eye ROI enhancement should preserve shape and safely clamp out-of-bounds boxes."""
    enhancer = AdaptiveLightingEnhancer()
    rng = np.random.default_rng(7)
    frame = rng.integers(30, 80, size=(200, 300, 3), dtype=np.uint8)

    # Partially out-of-bounds ROI box
    out = enhancer.enhance_eye_roi(frame, (-10, 20, 100, 60))
    assert out.shape == frame.shape
    assert out.dtype == frame.dtype
    # Pixels outside ROI remain untouched
    assert np.array_equal(out[150:, 200:], frame[150:, 200:])
    # Contrast inside ROI increases
    assert float(np.std(out[20:80, 0:90])) >= float(np.std(frame[20:80, 0:90]))


def test_draw_lighting_hud_and_grayscale_support():
    """HUD rendering and grayscale input processing should succeed cleanly."""
    enhancer = AdaptiveLightingEnhancer()
    gray = np.full((180, 240), 40, dtype=np.uint8)
    res_gray = enhancer.enhance(gray)
    assert res_gray.frame.shape == gray.shape
    assert res_gray.enhanced is True

    bgr = np.zeros((240, 320, 3), dtype=np.uint8)
    res_bgr = enhancer.enhance(bgr)
    annotated = enhancer.draw_lighting_hud(bgr.copy(), res_bgr)
    assert annotated.shape == bgr.shape
    assert np.any(annotated > 0)
