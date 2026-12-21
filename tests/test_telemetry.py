"""Module 16 Real-Time Performance Profiler & Benchmark Generator Unit Tests."""

import json
from pathlib import Path
import time
import numpy as np
import pytest

from app.telemetry.profiler import (
    PerformanceProfiler,
    TelemetryConfig,
    run_benchmark_suite,
)


def test_telemetry_config_defaults():
    """Verify default TelemetryConfig values."""
    cfg = TelemetryConfig()
    assert cfg.enable_profiling is True
    assert cfg.target_fps == 30.0
    assert cfg.frame_budget_ms == pytest.approx(33.33, abs=0.01)
    assert cfg.window_size >= 10


def test_telemetry_config_from_yaml(tmp_path: Path):
    """Verify loading TelemetryConfig from custom YAML."""
    yaml_content = """
telemetry:
  enable_profiling: false
  window_size: 60
  target_fps: 60.0
  frame_budget_ms: 16.67
  auto_export_on_exit: false
  output_dir: "custom_out"
"""
    cfg_file = tmp_path / "custom_telemetry.yaml"
    cfg_file.write_text(yaml_content, encoding="utf-8")

    cfg = TelemetryConfig.from_yaml(cfg_file)
    assert cfg.enable_profiling is False
    assert cfg.window_size == 60
    assert cfg.target_fps == 60.0
    assert cfg.frame_budget_ms == pytest.approx(16.67, abs=0.01)
    assert cfg.output_dir == "custom_out"


def test_profiler_records_stages_and_percentiles():
    """Profiler should accurately compute stage statistics, FPS, and frame-budget compliance."""
    profiler = PerformanceProfiler(TelemetryConfig(frame_budget_ms=30.0))

    for i in range(10):
        profiler.start_frame()
        profiler.record_stage("lighting", 5.0 + i * 0.5)
        profiler.record_stage("eye_track", 10.0)
        with profiler.stage("gaze"):
            time.sleep(0.001)
        profiler.end_frame()

    profiler.record_drop()

    rep = profiler.build_report()
    assert rep.total_frames == 10
    assert rep.dropped_frames == 1
    assert rep.drop_rate_pct == pytest.approx(1 / 11 * 100.0, abs=0.1)
    assert len(rep.stages) == 3

    lighting_stats = profiler.get_stage_stats("lighting")
    assert lighting_stats.count == 10
    assert lighting_stats.min_ms == pytest.approx(5.0, abs=0.01)
    assert lighting_stats.max_ms == pytest.approx(9.5, abs=0.01)
    assert lighting_stats.p95_ms >= lighting_stats.median_ms
    assert profiler.current_fps > 0


def test_profiler_exports_json_csv_markdown_and_chart(tmp_path: Path):
    """Exporting benchmark artifacts should create valid JSON, CSV, Markdown, and PNG files."""
    profiler = PerformanceProfiler()
    for i in range(8):
        profiler.start_frame()
        profiler.record_stage("lighting", 6.0 + (i % 3))
        profiler.record_stage("eye_track", 12.0 + (i % 2))
        profiler.record_stage("stabilizer", 0.5)
        profiler.end_frame()

    rep = profiler.build_report()
    j_path = profiler.export_json(tmp_path / "bench.json", rep)
    c_path = profiler.export_csv(tmp_path / "bench.csv", rep)
    m_path = profiler.export_markdown(tmp_path / "bench.md", rep)
    p_path = profiler.export_chart(tmp_path / "bench.png", rep)

    assert j_path.exists()
    parsed = json.loads(j_path.read_text(encoding="utf-8"))
    assert parsed["total_frames"] == 8
    assert len(parsed["stages"]) == 3

    assert c_path.exists()
    assert "lighting" in c_path.read_text(encoding="utf-8")

    assert m_path.exists()
    assert "AdaptiveEye Performance Benchmark Report" in m_path.read_text(encoding="utf-8")

    assert p_path is not None and p_path.exists()
    assert p_path.stat().st_size > 1000


def test_profiler_reset_and_disabled_mode():
    """Reset should wipe state; disabled mode should record nothing."""
    profiler = PerformanceProfiler()
    profiler.start_frame()
    profiler.record_stage("test", 4.0)
    profiler.end_frame()
    assert profiler.total_frames == 1

    profiler.reset()
    assert profiler.total_frames == 0
    assert profiler.build_report().stages == []

    disabled = PerformanceProfiler(TelemetryConfig(enable_profiling=False))
    disabled.start_frame()
    with disabled.stage("noop"):
        pass
    assert disabled.end_frame() == 0.0
    assert disabled.total_frames == 0


def test_draw_telemetry_hud():
    """HUD badge should render cleanly onto a frame."""
    profiler = PerformanceProfiler()
    profiler.start_frame()
    profiler.record_stage("lighting", 5.0)
    profiler.end_frame()

    canvas = np.zeros((240, 320, 3), dtype=np.uint8)
    out = profiler.draw_telemetry_hud(canvas)
    assert out.shape == canvas.shape
    assert np.any(out > 0)


def test_run_benchmark_suite_smoke(tmp_path: Path):
    """End-to-end synthetic benchmark suite should execute cleanly and emit reports."""
    rep = run_benchmark_suite(num_frames=4, width=320, height=240, output_dir=tmp_path, generate_chart=True)
    assert rep.total_frames == 4
    assert rep.avg_fps > 0
    assert (tmp_path / "performance_benchmark_report.json").exists()
    assert (tmp_path / "performance_benchmark_report.csv").exists()
    assert (tmp_path / "performance_benchmark_report.md").exists()
    assert (tmp_path / "performance_benchmark_chart.png").exists()
