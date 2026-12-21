# ADAPTIVE-EYE-CONTROL

# AdaptiveEye: Intelligent Webcam-Based Eye-Controlled Computer System

> **AdaptiveEye: An Intelligent Webcam-Based Eye-Controlled Computer System with Adaptive Gaze Calibration, Confidence-Aware Cursor Stabilization, Biometric Security, and Hands-Free Gestures.**

---

## 1. Overview
AdaptiveEye is an advanced engineering and research initiative designed to provide seamless, hands-free human-computer interaction using an ordinary, consumer-grade laptop webcam. The system accurately estimates gaze position, stabilizes cursor movements, detects intentional blinks for system clicks, enables head-tilt scrolling, and dynamically adapts calibration while enforcing strict biometric identity verification to prevent unauthorized takeovers in multi-person environments.

---

## 2. Core Capabilities
- **Biometric Identity Lock & Multi-Person Tolerance:** Real-time multi-face detection and ArcFace deep feature verification ensures only the authorized user controls the cursor. Bystanders are highlighted in blue and ignored without locking the system.
- **Iris & 3D Landmark Mesh:** 478 sub-pixel landmark detection using MediaPipe Face Mesh with a 12-edge 3D perspective wireframe bounding box, surface point cloud, and green orientation axes.
- **Compound Head-Eye Coordination:** Fused ocular iris tracking (75%) and subtle 3D head pose orientation (25%) for effortless screen-wide cursor travel.
- **Adaptive Calibration:** Dynamic compensation for posture shifts, distance changes, and head motion with instant one-tap `[SPACE]` / `[C]` center calibration.
- **Confidence-Aware Stabilization:** Speed-adaptive 1€-style Exponential Moving Average and Kalman filtering for jitter-free fixation and instant saccadic response.
- **Intentional Blink & Double-Click Engine:** Discriminates between natural involuntary blinks (<180 ms) and intentional conscious single clicks (~180–650 ms), with a dedicated rapid double-blink state machine (<700 ms).
- **Symmetrical Eyebrow Scrolling:** Effortless hands-free scrolling — raise eyebrows **UP** to scroll **UP**, lower eyebrows **DOWN** (slight frown) to scroll **DOWN**, and relax to stop immediately. Rigid eye-corner anchoring prevents blink/talking interference.
- **Instant Low-Latency Voice Feedback:** Persistent pre-warmed Windows SAPI speech engine (<50 ms latency) announces "Single Click", "Double Click", "Scroll Up", and "Scroll Down".
- **Clean Frontend & Background Tracking:** All tracking, ArcFace verification, lighting compensation, recovery, and profiling run silently in the background while debug markings stay hidden in User Mode (toggle live anytime with `[V]`).
- **Zero-Trust Safety Interlocks:** Strict startup Verification Gate blocks cursor control until the authorized face is confirmed, plus instant emergency corner override.

---

## 2A. Download & Use the Windows Desktop App (`.exe`)

No Python installation is needed on the target Windows 10/11 laptop.

### Option 1 — Download Pre-Built App
1. Go to this repository's **[Releases page](https://github.com/DurgA-5/ADAPTIVE-EYE-CONTROL/releases)** and download **`AdaptiveEye-Windows.zip`** *(if published by the maintainer)*.
2. Right-click the ZIP → **Extract All...** into a folder (e.g., `C:\AdaptiveEye`).
3. Keep `AdaptiveEye.exe` inside its extracted folder right alongside the **`_internal\`** folder.

### Option 2 — Build the `.exe` Yourself (From Source)
```powershell
.\scripts\build_windows_app.ps1
```
This creates a self-contained folder at `dist\AdaptiveEye\` (includes MediaPipe, OpenCV, ArcFace weights, Tkinter, and the Python 3.10.0 PyInstaller `dis` fix).

### Step-by-Step Usage
1. **Launch:** Double-click **`AdaptiveEye.exe`** (`dist\AdaptiveEye\AdaptiveEye.exe`).
2. **First-Time Setup Wizard (Helper):** Check readiness → enroll the authorized user's face (ensure only the user is visible) → optionally set a **4–6 digit Helper PIN** → enable/disable **Windows Auto-Start on login**.
3. **Verification Gate:** On every launch, AdaptiveEye keeps cursor control **strictly locked** until the enrolled user passes consecutive biometric checks.
4. **Eye Control (Clean View):** Look **Left / Right** to move naturally, **single blink** to left-click, **double blink** to double-click, **raise eyebrows UP** to scroll up, **lower eyebrows DOWN** to scroll down.
5. **Open Settings or Developer Reports:**
   - Click **`Helper / Settings`** or **`Developer Results`** at the bottom of the Verification Gate screen, **or** run:
     - `AdaptiveEye.exe gui` — Settings & Control Center
     - `AdaptiveEye.exe dev-ui` — Developer Analytics & Results Dashboard
     - `AdaptiveEye.exe reset-pin` — Emergency reset if a Helper PIN is forgotten
6. **How to Pause or Stop Anytime:**
   - **`F8`** — Pause / Resume eye mouse control anywhere
   - **`Q`** or **`ESC`** (on camera window) — Exit cleanly
   - **Move physical mouse to top-left corner `(0, 0)`** — Emergency disengage
   - **Task Manager (`Ctrl+Shift+Esc`)** → End `AdaptiveEye.exe` (or `Stop-Process -Name AdaptiveEye -Force`)

---

## 2B. Application Screenshots

### 1. Helper-Assisted First-Time Setup Wizard
![AdaptiveEye First-Time Setup Wizard](docs/screenshots/setup_wizard.png)

### 2. Strict Startup Biometric Verification Gate
![AdaptiveEye Verification Gate](docs/screenshots/verification_gate.png)

### 3. Minimal Settings & Control Center
![AdaptiveEye Control Center](docs/screenshots/control_center.png)

### 4. Developer Results Dashboard — Overview
![AdaptiveEye Developer Results Dashboard](docs/screenshots/developer_dashboard.png)

### 5. Developer Results Dashboard — Performance & Charts
![AdaptiveEye Performance & Charts](docs/screenshots/developer_performance.png)

---

## 3. Directory Layout
```text
AdaptiveEye/
├── app/                       # Main application source modules
│   ├── core/                  # Base dataclasses, logging, voice announcer, safety controller
│   ├── camera/                # Webcam initialization, mirroring, and streaming
│   ├── face_detection/        # Multi-face detection pipeline
│   ├── face_verification/     # ArcFace verification, enrollment & hysteresis
│   ├── person_tracking/       # Identity lock & centroid matching
│   ├── eye_tracking/          # Landmark & iris localization with EAR calculation
│   ├── gaze_estimation/       # Vector gaze mapping, 3D head pose & wireframe overlay
│   ├── calibration/           # 9-point screen polynomial calibration
│   ├── adaptive_calibration/  # Real-time posture drift compensator
│   ├── stabilization/         # Speed-adaptive EMA and confidence Kalman filters
│   ├── cursor_control/        # Win32 OS mouse dispatch & ballistic acceleration
│   ├── blink_detection/       # Temporal blink FSM for single/double clicking
│   ├── scrolling/             # Head-tilt continuous scrolling & edge engine
│   ├── lighting/              # Module 14: Adaptive CLAHE, gamma & glare suppression
│   ├── recovery/              # Module 15: Camera watchdog, occlusion & spike recovery
│   ├── telemetry/             # Module 16: Real-time profiler, CSV/JSON/MD/PNG benchmarks
│   ├── gui/                   # Module 17: Minimal Settings Control Center & Developer Dashboard
│   └── launcher/              # Windows App Shell: Setup Wizard, Startup Gate, PIN & Auto-Start
├── config/                    # YAML configuration files for all subsystems
├── data/                      # Enrolled biometric identity templates & datasets
├── experiments/               # Biometric & performance benchmark reports/charts
├── models/weights/            # ArcFace ONNX model weights (w600k_r50.onnx)
├── scripts/                   # Windows .exe build helper (PyInstaller)
└── tests/                     # Automated pytest test suite (163 unit tests)
```

---

## 4. Setup and Quickstart

### Prerequisites
- Windows 10/11 (64-bit)
- Python 3.10.x
- Integrated laptop webcam or external USB camera

### Installation
```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### Running the System
```powershell
# Launch the smart Windows Desktop App (Setup Wizard -> Verification Gate -> Eye Control):
.\.venv\Scripts\python.exe main.py app

# Launch the clean Settings & Control Center:
.\.venv\Scripts\python.exe main.py gui

# Launch the Developer Analytics & Results Dashboard:
.\.venv\Scripts\python.exe main.py dev-ui

# Run the helper-assisted First-Time Setup Wizard:
.\.venv\Scripts\python.exe main.py setup

# Run the strict Startup Biometric Verification Gate:
.\.venv\Scripts\python.exe main.py gate

# Emergency reset if a Helper/Developer PIN is forgotten:
.\.venv\Scripts\python.exe main.py reset-pin

# Launch full live real-time OS cursor control directly:
.\.venv\Scripts\python.exe main.py control-mouse

# Preview adaptive lighting & contrast compensation (Module 14):
.\.venv\Scripts\python.exe main.py lighting

# Generate performance benchmark reports & PNG chart (Module 16):
.\.venv\Scripts\python.exe main.py benchmark --frames 60

# Enroll authorized face identity:
.\.venv\Scripts\python.exe main.py enroll --name "DurgaPrasad"

# Run biometric verification:
.\.venv\Scripts\python.exe main.py verify

# Run 9-point screen calibration:
.\.venv\Scripts\python.exe main.py calibrate
```

### Live Keyboard Controls:
| Key | Function |
|---|---|
| **`[SPACE]`** or **`[C]`** | Lock center gaze calibration & center mouse |
| **`[M]`** | Toggle between Compound mode and Pure Iris mode |
| **`[L]`** | Toggle Adaptive Lighting & Contrast ON / OFF |
| **`[V]`** | Toggle Developer Debug Face Markings ON / OFF (hidden by default) |
| **`[F8]`** | Pause / Resume eye mouse control |
| **`[+]` / `[-]`** | Increase / Decrease cursor speed & reach sensitivity |
| **`[S]`** | Toggle scrolling ON / OFF |
| **`[Q]`** or **`[ESC]`** | Exit application cleanly |

---

## 5. Automated Verification Test Suite
```powershell
.\.venv\Scripts\pytest tests/ -v
```
*(All 120 unit tests pass with 100% success).*
