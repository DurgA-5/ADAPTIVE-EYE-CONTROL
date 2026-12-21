"""AdaptiveEye - Module 16: Real-Time Performance Profiler & Benchmark Generator.

Provides microsecond-resolution latency profiling for every stage of the AdaptiveEye
pipeline, rolling FPS and frame-budget compliance metrics, memory tracking, compact
HUD overlays, and one-command academic benchmark exporters (JSON, Markdown, CSV, PNG).
"""

from collections import deque
from contextlib import contextmanager
import csv
import ctypes
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import platform
import time
from typing import Any, Deque, Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from app.core.logger import get_logger

logger = get_logger("TelemetryProfiler")


def _get_process_memory_mb() -> float:
    """Return current process RSS / working-set memory in MB without hard external deps."""
    try:
        import psutil  # type: ignore

        return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        pass

    if platform.system() == "Windows":
        try:
            import ctypes.wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.wintypes.DWORD),
                    ("PageFaultCount", ctypes.wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                ctypes.wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return float(counters.WorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            pass
    return 0.0


@dataclass
class TelemetryConfig:
    """Strongly-typed parameters for performance profiling and benchmarking."""

    enable_profiling: bool = True
    window_size: int = 120
    target_fps: float = 30.0
    frame_budget_ms: float = 33.33
    sample_memory_every_n_frames: int = 15
    auto_export_on_exit: bool = True
    output_dir: str = "experiments"
    generate_charts: bool = True

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "TelemetryConfig":
        """Load telemetry configuration from YAML with safe defaults."""
        if not yaml_path.exists():
            logger.warning("Telemetry config not found at %s; using defaults.", yaml_path)
            return cls()
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        t_data = data.get("telemetry", {})
        return cls(
            enable_profiling=bool(t_data.get("enable_profiling", True)),
            window_size=int(t_data.get("window_size", 120)),
            target_fps=float(t_data.get("target_fps", 30.0)),
            frame_budget_ms=float(t_data.get("frame_budget_ms", 33.33)),
            sample_memory_every_n_frames=int(t_data.get("sample_memory_every_n_frames", 15)),
            auto_export_on_exit=bool(t_data.get("auto_export_on_exit", True)),
            output_dir=str(t_data.get("output_dir", "experiments")),
            generate_charts=bool(t_data.get("generate_charts", True)),
        )


@dataclass
class StageStats:
    """Aggregated latency statistics for a single pipeline stage."""

    stage: str
    count: int = 0
    mean_ms: float = 0.0
    median_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0
    share_pct: float = 0.0


@dataclass
class BenchmarkReport:
    """Complete performance benchmark summary ready for JSON/Markdown/CSV/chart export."""

    generated_at: str
    total_frames: int
    dropped_frames: int
    drop_rate_pct: float
    duration_s: float
    avg_fps: float
    target_fps: float
    frame_budget_ms: float
    budget_compliance_pct: float
    current_memory_mb: float
    peak_memory_mb: float
    stages: List[StageStats] = field(default_factory=list)
    total_frame_stats: Optional[StageStats] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize report to a JSON-compatible dictionary."""
        return {
            "generated_at": self.generated_at,
            "total_frames": self.total_frames,
            "dropped_frames": self.dropped_frames,
            "drop_rate_pct": self.drop_rate_pct,
            "duration_s": self.duration_s,
            "avg_fps": self.avg_fps,
            "target_fps": self.target_fps,
            "frame_budget_ms": self.frame_budget_ms,
            "budget_compliance_pct": self.budget_compliance_pct,
            "current_memory_mb": self.current_memory_mb,
            "peak_memory_mb": self.peak_memory_mb,
            "total_frame_stats": asdict(self.total_frame_stats) if self.total_frame_stats else None,
            "stages": [asdict(s) for s in self.stages],
            "metadata": self.metadata,
        }


class PerformanceProfiler:
    """High-resolution rolling profiler for the AdaptiveEye real-time pipeline."""

    def __init__(self, config: Optional[TelemetryConfig] = None) -> None:
        self.config = config or TelemetryConfig()
        self._window = max(10, int(self.config.window_size))
        self._stage_samples: Dict[str, List[float]] = {}
        self._stage_order: List[str] = []
        self._frame_times_ms: List[float] = []
        self._rolling_frame_times_ms: Deque[float] = deque(maxlen=self._window)
        self._rolling_timestamps: Deque[float] = deque(maxlen=self._window)
        self._frame_start: Optional[float] = None
        self._session_start: Optional[float] = None
        self.total_frames: int = 0
        self.dropped_frames: int = 0
        self.frames_within_budget: int = 0
        self.current_memory_mb: float = 0.0
        self.peak_memory_mb: float = 0.0

    def reset(self) -> None:
        """Clear all recorded timing samples and counters."""
        self._stage_samples.clear()
        self._stage_order.clear()
        self._frame_times_ms.clear()
        self._rolling_frame_times_ms.clear()
        self._rolling_timestamps.clear()
        self._frame_start = None
        self._session_start = None
        self.total_frames = 0
        self.dropped_frames = 0
        self.frames_within_budget = 0
        self.current_memory_mb = 0.0
        self.peak_memory_mb = 0.0

    def start_frame(self) -> None:
        """Mark the beginning of a pipeline frame."""
        if not self.config.enable_profiling:
            return
        now = time.perf_counter()
        if self._session_start is None:
            self._session_start = now
        self._frame_start = now

    def end_frame(self) -> float:
        """Mark the end of a pipeline frame and return its duration in milliseconds."""
        if not self.config.enable_profiling or self._frame_start is None:
            return 0.0
        now = time.perf_counter()
        elapsed_ms = (now - self._frame_start) * 1000.0
        self._frame_start = None

        self.total_frames += 1
        self._frame_times_ms.append(elapsed_ms)
        self._rolling_frame_times_ms.append(elapsed_ms)
        self._rolling_timestamps.append(now)

        if elapsed_ms <= self.config.frame_budget_ms:
            self.frames_within_budget += 1

        if self.total_frames == 1 or self.total_frames % max(1, self.config.sample_memory_every_n_frames) == 0:
            mem = _get_process_memory_mb()
            if mem > 0.0:
                self.current_memory_mb = mem
                if mem > self.peak_memory_mb:
                    self.peak_memory_mb = mem

        return elapsed_ms

    def record_drop(self) -> None:
        """Increment the dropped frame counter."""
        if self.config.enable_profiling:
            self.dropped_frames += 1

    def record_stage(self, name: str, duration_ms: float) -> None:
        """Directly record a stage latency sample in milliseconds."""
        if not self.config.enable_profiling:
            return
        if name not in self._stage_samples:
            self._stage_samples[name] = []
            self._stage_order.append(name)
        self._stage_samples[name].append(max(0.0, float(duration_ms)))

    @contextmanager
    def stage(self, name: str) -> Generator[None, None, None]:
        """Context manager measuring execution time of a named pipeline stage."""
        if not self.config.enable_profiling:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.record_stage(name, (time.perf_counter() - t0) * 1000.0)

    @property
    def current_fps(self) -> float:
        """Compute rolling FPS from recent frame timestamps."""
        if len(self._rolling_timestamps) >= 2:
            span = self._rolling_timestamps[-1] - self._rolling_timestamps[0]
            if span > 1e-6:
                return (len(self._rolling_timestamps) - 1) / span
        if self._rolling_frame_times_ms:
            avg_ms = sum(self._rolling_frame_times_ms) / len(self._rolling_frame_times_ms)
            if avg_ms > 1e-6:
                return 1000.0 / avg_ms
        return 0.0

    @property
    def last_frame_ms(self) -> float:
        """Return the most recent frame latency in milliseconds."""
        return self._rolling_frame_times_ms[-1] if self._rolling_frame_times_ms else 0.0

    @staticmethod
    def _compute_stats(name: str, samples: List[float], total_mean_ms: float = 0.0) -> StageStats:
        """Compute summary percentiles for a list of latency samples."""
        if not samples:
            return StageStats(stage=name)
        arr = np.asarray(samples, dtype=np.float64)
        mean_val = float(np.mean(arr))
        share = (mean_val / total_mean_ms * 100.0) if total_mean_ms > 1e-6 else 0.0
        return StageStats(
            stage=name,
            count=int(arr.size),
            mean_ms=round(mean_val, 3),
            median_ms=round(float(np.median(arr)), 3),
            p95_ms=round(float(np.percentile(arr, 95)), 3),
            p99_ms=round(float(np.percentile(arr, 99)), 3),
            min_ms=round(float(np.min(arr)), 3),
            max_ms=round(float(np.max(arr)), 3),
            share_pct=round(share, 1),
        )

    def get_stage_stats(self, name: str) -> StageStats:
        """Return aggregated statistics for a named stage."""
        total_mean = float(np.mean(self._frame_times_ms)) if self._frame_times_ms else 0.0
        return self._compute_stats(name, self._stage_samples.get(name, []), total_mean_ms=total_mean)

    def build_report(self, metadata: Optional[Dict[str, Any]] = None) -> BenchmarkReport:
        """Compile a full BenchmarkReport across all recorded frames and stages."""
        total_mean = float(np.mean(self._frame_times_ms)) if self._frame_times_ms else 0.0
        sum_stage_means = sum(float(np.mean(v)) for v in self._stage_samples.values() if v)
        denom = total_mean if total_mean > 1e-6 else sum_stage_means

        stages = [
            self._compute_stats(name, self._stage_samples[name], total_mean_ms=denom)
            for name in self._stage_order
        ]
        total_stats = (
            self._compute_stats("TOTAL_FRAME", self._frame_times_ms, total_mean_ms=total_mean)
            if self._frame_times_ms
            else None
        )

        duration_s = 0.0
        if self._session_start is not None and self._rolling_timestamps:
            duration_s = max(0.0, self._rolling_timestamps[-1] - self._session_start)
        elif self._frame_times_ms:
            duration_s = sum(self._frame_times_ms) / 1000.0

        total_attempts = self.total_frames + self.dropped_frames
        drop_rate = (self.dropped_frames / total_attempts * 100.0) if total_attempts > 0 else 0.0
        compliance = (self.frames_within_budget / self.total_frames * 100.0) if self.total_frames > 0 else 0.0
        avg_fps = (1000.0 / total_mean) if total_mean > 1e-6 else 0.0

        return BenchmarkReport(
            generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            total_frames=self.total_frames,
            dropped_frames=self.dropped_frames,
            drop_rate_pct=round(drop_rate, 2),
            duration_s=round(duration_s, 3),
            avg_fps=round(avg_fps, 2),
            target_fps=self.config.target_fps,
            frame_budget_ms=self.config.frame_budget_ms,
            budget_compliance_pct=round(compliance, 2),
            current_memory_mb=round(self.current_memory_mb, 2),
            peak_memory_mb=round(self.peak_memory_mb, 2),
            stages=stages,
            total_frame_stats=total_stats,
            metadata=metadata or {
                "platform": platform.platform(),
                "python_version": platform.python_version(),
                "processor": platform.processor() or "Unknown",
            },
        )

    def print_summary(self, report: Optional[BenchmarkReport] = None) -> None:
        """Print a formatted latency & FPS benchmark summary table to stdout."""
        rep = report or self.build_report()
        print("\n========================================================================")
        print("   AdaptiveEye Module 16: Real-Time Performance Benchmark Summary")
        print("========================================================================")
        print(f"Frames: {rep.total_frames} | Dropped: {rep.dropped_frames} ({rep.drop_rate_pct:.2f}%) | Duration: {rep.duration_s:.2f}s")
        print(f"Avg FPS: {rep.avg_fps:.2f} (Target: {rep.target_fps:.1f}) | Budget <= {rep.frame_budget_ms:.1f}ms: {rep.budget_compliance_pct:.1f}%")
        if rep.peak_memory_mb > 0:
            print(f"Memory: Current {rep.current_memory_mb:.1f} MB | Peak {rep.peak_memory_mb:.1f} MB")
        print("------------------------------------------------------------------------")
        print(f"{'Stage':<20} {'Mean(ms)':>9} {'Med(ms)':>9} {'P95(ms)':>9} {'Max(ms)':>9} {'Share%':>8}")
        print("------------------------------------------------------------------------")
        for s in rep.stages:
            print(f"{s.stage:<20} {s.mean_ms:>9.2f} {s.median_ms:>9.2f} {s.p95_ms:>9.2f} {s.max_ms:>9.2f} {s.share_pct:>7.1f}%")
        if rep.total_frame_stats:
            t = rep.total_frame_stats
            print("------------------------------------------------------------------------")
            print(f"{t.stage:<20} {t.mean_ms:>9.2f} {t.median_ms:>9.2f} {t.p95_ms:>9.2f} {t.max_ms:>9.2f} {'100.0%':>8}")
        print("========================================================================\n")

    def export_json(self, output_path: Path, report: Optional[BenchmarkReport] = None) -> Path:
        """Write benchmark report as formatted JSON."""
        rep = report or self.build_report()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
        return output_path

    def export_csv(self, output_path: Path, report: Optional[BenchmarkReport] = None) -> Path:
        """Write per-stage latency statistics to CSV for thesis/spreadsheet analysis."""
        rep = report or self.build_report()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        rows = list(rep.stages)
        if rep.total_frame_stats:
            rows.append(rep.total_frame_stats)

        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["stage", "count", "mean_ms", "median_ms", "p95_ms", "p99_ms", "min_ms", "max_ms", "share_pct"])
            for s in rows:
                writer.writerow([s.stage, s.count, s.mean_ms, s.median_ms, s.p95_ms, s.p99_ms, s.min_ms, s.max_ms, s.share_pct])
        return output_path

    def export_markdown(self, output_path: Path, report: Optional[BenchmarkReport] = None) -> Path:
        """Write an academic report-ready Markdown benchmark summary."""
        rep = report or self.build_report()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# AdaptiveEye Performance Benchmark Report",
            "",
            f"- **Generated:** {rep.generated_at}",
            f"- **Frames Processed:** {rep.total_frames} (Dropped: {rep.dropped_frames}, {rep.drop_rate_pct:.2f}%)",
            f"- **Average FPS:** {rep.avg_fps:.2f} FPS (Target: {rep.target_fps:.1f} FPS)",
            f"- **Frame Budget Compliance (<= {rep.frame_budget_ms:.2f} ms):** {rep.budget_compliance_pct:.1f}%",
            f"- **Peak Process Memory:** {rep.peak_memory_mb:.1f} MB",
            "",
            "## Stage-by-Stage Latency Breakdown",
            "",
            "| Stage | Samples | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) | Min (ms) | Max (ms) | Share (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for s in rep.stages:
            lines.append(
                f"| `{s.stage}` | {s.count} | {s.mean_ms:.2f} | {s.median_ms:.2f} | "
                f"{s.p95_ms:.2f} | {s.p99_ms:.2f} | {s.min_ms:.2f} | {s.max_ms:.2f} | {s.share_pct:.1f}% |"
            )
        if rep.total_frame_stats:
            t = rep.total_frame_stats
            lines.append(
                f"| **`{t.stage}`** | **{t.count}** | **{t.mean_ms:.2f}** | **{t.median_ms:.2f}** | "
                f"**{t.p95_ms:.2f}** | **{t.p99_ms:.2f}** | **{t.min_ms:.2f}** | **{t.max_ms:.2f}** | **100.0%** |"
            )
        lines.append("")
        output_path.write_text("\n".join(lines), encoding="utf-8")
        return output_path

    def export_chart(self, output_path: Path, report: Optional[BenchmarkReport] = None) -> Optional[Path]:
        """Generate a dual-panel latency breakdown & frame timeline chart (headless PNG)."""
        rep = report or self.build_report()
        if not rep.stages and not self._frame_times_ms:
            return None

        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:
            logger.warning("Skipping chart generation (matplotlib unavailable): %s", exc)
            return None

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
        fig.suptitle(
            f"AdaptiveEye Pipeline Performance  |  Avg {rep.avg_fps:.1f} FPS  |  Budget <= {rep.frame_budget_ms:.1f} ms",
            fontsize=11,
            fontweight="bold",
        )

        # Panel 1: Stage mean vs P95 latency
        if rep.stages:
            names = [s.stage for s in rep.stages]
            means = [s.mean_ms for s in rep.stages]
            p95s = [s.p95_ms for s in rep.stages]
            y_pos = np.arange(len(names))
            ax1.barh(y_pos, p95s, color="#f4a261", alpha=0.55, label="P95 Latency")
            ax1.barh(y_pos, means, color="#2a9d8f", label="Mean Latency")
            ax1.set_yticks(y_pos)
            ax1.set_yticklabels(names, fontsize=9)
            ax1.invert_yaxis()
            ax1.set_xlabel("Latency (ms)")
            ax1.set_title("Per-Stage Latency (Mean vs P95)")
            ax1.grid(axis="x", linestyle="--", alpha=0.4)
            ax1.legend(loc="lower right", fontsize=8)

        # Panel 2: Total frame time timeline
        if self._frame_times_ms:
            xs = np.arange(1, len(self._frame_times_ms) + 1)
            ax2.plot(xs, self._frame_times_ms, color="#264653", linewidth=1.2, label="Total Frame (ms)")
            ax2.axhline(
                rep.frame_budget_ms,
                color="#e63946",
                linestyle="--",
                linewidth=1.2,
                label=f"{rep.target_fps:.0f} FPS Budget ({rep.frame_budget_ms:.1f} ms)",
            )
            ax2.set_xlabel("Frame #")
            ax2.set_ylabel("Latency (ms)")
            ax2.set_title("End-to-End Frame Latency Timeline")
            ax2.grid(True, linestyle="--", alpha=0.4)
            ax2.legend(loc="upper right", fontsize=8)

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(str(output_path), dpi=140)
        plt.close(fig)
        return output_path

    def draw_telemetry_hud(
        self,
        canvas: np.ndarray,
        position: Tuple[int, int] = (12, 130),
    ) -> np.ndarray:
        """Render compact FPS, frame latency, and memory telemetry badge."""
        if canvas is None or canvas.size == 0 or not self.config.enable_profiling:
            return canvas

        fps = self.current_fps
        frame_ms = self.last_frame_ms
        if fps >= self.config.target_fps * 0.85:
            color = (0, 230, 110)
        elif fps >= self.config.target_fps * 0.55:
            color = (0, 210, 255)
        else:
            color = (0, 100, 255)

        text = f"Perf: {fps:4.1f} FPS | {frame_ms:4.1f}ms"
        if self.current_memory_mb > 0.0:
            text += f" | RAM:{self.current_memory_mb:.0f}MB"

        x, y = position
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(canvas, (x - 4, y - th - 5), (x + tw + 6, y + 5), (18, 18, 22), -1)
        cv2.rectangle(canvas, (x - 4, y - th - 5), (x + tw + 6, y + 5), color, 1)
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
        return canvas


def run_benchmark_suite(
    num_frames: int = 60,
    width: int = 1280,
    height: int = 720,
    output_dir: Optional[Path] = None,
    generate_chart: bool = True,
) -> BenchmarkReport:
    """Execute a reproducible synthetic benchmark across the core AdaptiveEye pipeline."""
    from app.blink_detection.detector import BlinkClickDetector, BlinkDetectorConfig
    from app.eye_tracking.tracker import EyeTracker, EyeTrackingConfig
    from app.gaze_estimation.estimator import GazeConfig, GazeEstimator
    from app.lighting.enhancer import AdaptiveLightingEnhancer, LightingConfig
    from app.recovery.manager import RecoveryConfig, RecoveryManager
    from app.scrolling.scroller import EyeScroller, ScrollingConfig
    from app.stabilization.stabilizer import AdaptiveCursorStabilizer, StabilizerConfig

    cfg = TelemetryConfig.from_yaml(Path("config/telemetry_config.yaml"))
    out_dir = Path(output_dir or cfg.output_dir)
    profiler = PerformanceProfiler(cfg)

    lighting = AdaptiveLightingEnhancer(LightingConfig.from_yaml(Path("config/lighting_config.yaml")))
    eye_tracker = EyeTracker(EyeTrackingConfig(refine_landmarks=True, max_num_faces=1))
    gaze_est = GazeEstimator(GazeConfig.from_yaml(Path("config/gaze_estimation_config.yaml")))
    recovery = RecoveryManager(RecoveryConfig.from_yaml(Path("config/recovery_config.yaml")))
    stabilizer = AdaptiveCursorStabilizer(StabilizerConfig.from_yaml(Path("config/stabilization_config.yaml")))
    blink = BlinkClickDetector(BlinkDetectorConfig.from_yaml(Path("config/blink_detection_config.yaml")))
    scroller = EyeScroller(ScrollingConfig.from_yaml(Path("config/scrolling_config.yaml")))

    # Synthetic textured low-light frame to exercise CLAHE/gamma and MediaPipe honestly
    rng = np.random.default_rng(42)
    sample_frame = rng.integers(35, 95, size=(height, width, 3), dtype=np.uint8)

    try:
        # Warmup pass (excluded from report)
        for _ in range(3):
            p = lighting.enhance(sample_frame).frame
            eye_tracker.process(p)

        for _ in range(max(1, num_frames)):
            profiler.start_frame()

            with profiler.stage("lighting"):
                proc = lighting.enhance(sample_frame).frame

            with profiler.stage("eye_track"):
                eye_feats = eye_tracker.process(proc)

            with profiler.stage("gaze"):
                gaze_res = gaze_est.estimate(proc, eye_feats)

            with profiler.stage("recovery"):
                rec = recovery.evaluate_frame(
                    gaze_res.screen_x, gaze_res.screen_y, gaze_res.is_valid, eye_feats.has_eyes
                )

            with profiler.stage("stabilizer"):
                stab = stabilizer.stabilize(
                    rec.safe_x, rec.safe_y, confidence=gaze_res.confidence, is_valid=rec.is_safe_to_move
                )

            with profiler.stage("blink_scroll"):
                blink.process(eye_feats, cursor_x=stab.screen_x, cursor_y=stab.screen_y)
                scroller.process(cursor_y=stab.screen_y, screen_h=1080, cursor_x=stab.screen_x, is_active=True)

            profiler.end_frame()
    finally:
        eye_tracker.close()

    report = profiler.build_report(
        metadata={
            "mode": "synthetic_pipeline_benchmark",
            "resolution": f"{width}x{height}",
            "platform": platform.platform(),
            "python_version": platform.python_version(),
        }
    )

    profiler.print_summary(report)
    json_path = profiler.export_json(out_dir / "performance_benchmark_report.json", report)
    csv_path = profiler.export_csv(out_dir / "performance_benchmark_report.csv", report)
    md_path = profiler.export_markdown(out_dir / "performance_benchmark_report.md", report)
    print(f"Saved JSON report:     {json_path}")
    print(f"Saved CSV report:      {csv_path}")
    print(f"Saved Markdown report: {md_path}")

    if generate_chart and cfg.generate_charts:
        chart_path = profiler.export_chart(out_dir / "performance_benchmark_chart.png", report)
        if chart_path:
            print(f"Saved Chart PNG:       {chart_path}")

    return report
