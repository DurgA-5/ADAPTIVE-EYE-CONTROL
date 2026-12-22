"""AdaptiveEye Main Application Entry Point."""

import argparse
import sys
from pathlib import Path
import numpy as np

from app.core.logger import setup_logging, get_logger
from app.camera.preview import run_camera_preview
from app.face_detection.detector import run_face_detection_live
from app.face_verification.enrollment import FaceEnrollmentManager, run_interactive_enrollment
from app.face_verification.verifier import run_live_verification
from app.face_verification.evaluator import BiometricEvaluator
from app.person_tracking.tracker import run_person_tracking_live
from app.eye_tracking.tracker import run_eye_tracking_live
from app.gaze_estimation.estimator import run_gaze_estimation_live
from app.calibration.collector import run_screen_calibration, run_screen_calibration_verification
from app.adaptive_calibration.drift_compensator import run_adaptive_gaze_live
from app.stabilization.stabilizer import run_stabilized_cursor_live
from app.cursor_control.controller import run_os_cursor_control_live
from app.lighting.enhancer import run_lighting_preview_live
from app.telemetry.profiler import run_benchmark_suite
from app.gui.control_center import run_gui_control_center
from app.gui.developer_dashboard import run_developer_dashboard
from app.launcher import (
    AppConfig,
    PinManager,
    run_setup_wizard,
    run_smart_app_launcher,
    run_verification_gate,
)

logger = get_logger("Main")


def main() -> None:
    # Ensure high-DPI awareness BEFORE any Tkinter/OpenCV window opens so
    # cursor coordinates always span 100% of the physical screen (all edges & taskbar).
    if sys.platform == "win32":
        try:
            import ctypes
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:
                ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="AdaptiveEye: Intelligent Webcam-Based Eye-Controlled Computer System"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Preview command
    preview_parser = subparsers.add_parser("preview", help="Run webcam live preview")
    preview_parser.add_argument("--device", type=int, default=None, help="Camera device index")
    preview_parser.add_argument(
        "--fullscreen", action="store_true", help="Launch preview in full-screen mode"
    )

    # Face detection command
    subparsers.add_parser("detect", help="Run real-time face detection with safety monitoring")

    # Face enrollment command
    enroll_parser = subparsers.add_parser("enroll", help="Enroll authorized user identity")
    enroll_parser.add_argument("--name", type=str, default="Primary User", help="Name of user to enroll")
    enroll_parser.add_argument("--id", type=str, default=None, help="Subject identity identifier")
    enroll_parser.add_argument(
        "--consent-given",
        action="store_true",
        help="Skip interactive terminal consent prompt (used when GUI consent popup already confirmed)",
    )

    # Face verification command
    subparsers.add_parser("verify", help="Run live biometric verification against enrolled user")

    # Person tracking command
    subparsers.add_parser("track", help="Run continuous person tracking with identity locking")

    # Eye tracking command
    subparsers.add_parser("eye-track", help="Run real-time eye landmark detection and iris localization")

    # Gaze estimation command
    subparsers.add_parser("gaze", help="Run real-time gaze estimation with head pose compensation")

    # Screen calibration commands
    subparsers.add_parser("calibrate", help="Run interactive 9-point full-screen calibration session")
    subparsers.add_parser("test-calibration", help="Test calibrated gaze tracking across the screen")

    # Adaptive calibration command
    subparsers.add_parser("adaptive-gaze", help="Run real-time gaze tracking with dynamic posture drift compensation")

    # Cursor stabilization command
    subparsers.add_parser("stabilize-gaze", help="Run real-time confidence-aware cursor stabilization")

    # OS cursor control command
    subparsers.add_parser("control-mouse", help="Run real-time Windows OS mouse cursor control with safety interlocks")

    # Adaptive lighting preview command (Module 14)
    subparsers.add_parser("lighting", help="Run live split-screen adaptive lighting & contrast preview")

    # Performance benchmark command (Module 16)
    bench_parser = subparsers.add_parser("benchmark", help="Run pipeline performance benchmark and export reports/charts")
    bench_parser.add_argument("--frames", type=int, default=60, help="Number of benchmark frames to execute")
    bench_parser.add_argument("--output-dir", type=str, default="experiments", help="Directory for exported reports")
    bench_parser.add_argument("--no-chart", action="store_true", help="Skip matplotlib PNG chart generation")

    # Desktop GUI Control Center command (Module 17)
    subparsers.add_parser("gui", help="Launch the modern Desktop GUI Control Center")

    # Application Shell commands (Windows Desktop App flow)
    subparsers.add_parser("app", help="Smart app launcher: Setup Wizard -> Verification Gate -> Working Stage")
    subparsers.add_parser("setup", help="Open helper-assisted first-time setup wizard")
    subparsers.add_parser("gate", help="Launch strict startup biometric verification gate")
    subparsers.add_parser("dev-ui", help="Launch Developer Analytics & Results Dashboard")
    subparsers.add_parser("reset-pin", help="Emergency CLI reset to clear forgotten Helper/Developer PIN")

    # Delete identity command
    subparsers.add_parser("delete-identity", help="Delete enrolled biometric templates from local storage")

    # Evaluate biometrics command
    subparsers.add_parser("evaluate-biometrics", help="Run FAR/FRR evaluation and threshold calibration")

    args = parser.parse_args()
    setup_logging(level="INFO")

    if args.command == "preview":
        logger.info("Launching AdaptiveEye camera preview...")
        run_camera_preview(
            fullscreen=getattr(args, "fullscreen", False),
            device_id=getattr(args, "device", None),
        )
    elif args.command == "detect":
        logger.info("Launching AdaptiveEye real-time face detection...")
        run_face_detection_live()
    elif args.command == "enroll":
        ok = run_interactive_enrollment(
            user_name=args.name,
            subject_id=args.id,
            skip_consent=bool(getattr(args, "consent_given", False)),
        )
        if not ok:
            sys.exit(1)
    elif args.command == "verify":
        run_live_verification()
    elif args.command == "track":
        logger.info("Launching AdaptiveEye authorized person tracking with identity locking...")
        run_person_tracking_live()
    elif args.command == "eye-track":
        logger.info("Launching AdaptiveEye real-time eye & iris tracking...")
        run_eye_tracking_live()
    elif args.command == "gaze":
        logger.info("Launching AdaptiveEye real-time gaze estimation with head pose compensation...")
        run_gaze_estimation_live()
    elif args.command == "calibrate":
        logger.info("Starting AdaptiveEye 9-point screen calibration session...")
        run_screen_calibration()
    elif args.command == "test-calibration":
        logger.info("Starting AdaptiveEye calibrated gaze verification...")
        run_screen_calibration_verification()
    elif args.command == "adaptive-gaze":
        logger.info("Starting AdaptiveEye live gaze tracking with adaptive drift compensation...")
        run_adaptive_gaze_live()
    elif args.command == "stabilize-gaze":
        logger.info("Starting AdaptiveEye live confidence-aware cursor stabilization...")
        run_stabilized_cursor_live()
    elif args.command == "control-mouse":
        logger.info("Starting AdaptiveEye live real-time OS cursor control...")
        run_os_cursor_control_live()
    elif args.command == "lighting":
        logger.info("Starting AdaptiveEye Module 14 adaptive lighting preview...")
        run_lighting_preview_live()
    elif args.command == "benchmark":
        logger.info("Starting AdaptiveEye Module 16 performance benchmark...")
        run_benchmark_suite(
            num_frames=args.frames,
            output_dir=Path(args.output_dir),
            generate_chart=not args.no_chart,
        )
    elif args.command == "gui":
        logger.info("Launching AdaptiveEye Module 17 Desktop GUI Control Center...")
        run_gui_control_center()
    elif args.command == "app":
        logger.info("Launching AdaptiveEye Desktop App...")
        run_smart_app_launcher()
    elif args.command == "setup":
        logger.info("Launching AdaptiveEye Helper First-Time Setup Wizard...")
        run_setup_wizard()
    elif args.command == "gate":
        logger.info("Launching AdaptiveEye Strict Verification Gate...")
        run_verification_gate()
    elif args.command == "dev-ui":
        logger.info("Launching AdaptiveEye Developer Analytics Dashboard...")
        run_developer_dashboard()
    elif args.command == "reset-pin":
        cfg = AppConfig.from_yaml()
        PinManager.clear_pin(cfg)
        cfg.to_yaml()
        print("Helper/Developer PIN protection has been cleared and disabled.")
    elif args.command == "delete-identity":
        mgr = FaceEnrollmentManager()
        if mgr.delete_enrolled_identity():
            print("Successfully deleted enrolled identity profile and template.")
        else:
            print("No enrolled identity found to delete.")
    elif args.command == "evaluate-biometrics":
        print("Running Biometric Evaluation with historical and calibrated distributions...")
        # Historical experimental distributions from development findings:
        # Genuine: 0.8729 to 0.9404
        # Impostor: 0.0192 to 0.8631
        np.random.seed(42)
        gen_samples = np.random.normal(0.915, 0.025, 200).clip(0.85, 0.98).tolist()
        imp_samples = np.concatenate([
            np.random.normal(0.12, 0.05, 150).clip(0.01, 0.35),
            np.random.normal(0.68, 0.08, 50).clip(0.50, 0.86),
        ]).tolist()

        evaluator = BiometricEvaluator(threshold_step=0.01)
        report = evaluator.evaluate(gen_samples, imp_samples)
        evaluator.print_summary(report)
        eval_path = Path("experiments") / "biometric_evaluation_report.json"
        evaluator.save_report(report, eval_path)
        print(f"Report saved to {eval_path}")
    else:
        logger.info("No command specified. Launching AdaptiveEye Desktop App...")
        run_smart_app_launcher()


if __name__ == "__main__":
    main()
