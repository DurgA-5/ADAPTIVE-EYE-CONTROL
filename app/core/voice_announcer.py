"""AdaptiveEye Voice Speech & Audio Feedback Engine.

Provides ultra-low-latency asynchronous spoken feedback for click and scroll gestures
(e.g. "Single Click", "Double Click", "Scroll Up", "Scroll Down") using a single
persistent pre-warmed Windows SAPI SpeechSynthesizer session (<50 ms latency instead
of spawning a new PowerShell process per announcement).
"""

import queue
import subprocess
import threading
import time
from typing import Optional

from app.core.logger import get_logger

logger = get_logger("VoiceAnnouncer")


class VoiceAnnouncer:
    """Asynchronous, low-latency, rate-limited spoken voice announcer."""

    _instance: Optional["VoiceAnnouncer"] = None
    _lock = threading.Lock()

    def __init__(self, enabled: bool = True, speech_rate: int = 3) -> None:
        self.enabled = enabled
        self.speech_rate = max(-10, min(10, int(speech_rate)))
        self._queue: "queue.Queue[str]" = queue.Queue(maxsize=4)
        self._last_speech_time: dict = {}
        self._is_running = True
        self._synth_proc: Optional[subprocess.Popen] = None

        self._worker_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self._worker_thread.start()
        logger.info("VoiceAnnouncer initialized (enabled=%s, rate=%d)", self.enabled, self.speech_rate)

    @classmethod
    def get_instance(cls) -> "VoiceAnnouncer":
        """Singleton accessor for global voice announcer."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def speak(self, phrase: str, min_interval_s: float = 0.0) -> None:
        """Enqueue phrase to be spoken immediately on the warm SAPI thread."""
        if not self.enabled or not phrase:
            return

        now = time.perf_counter()
        if min_interval_s > 0.0:
            last_time = self._last_speech_time.get(phrase, -999.0)
            if now - last_time < min_interval_s:
                return
            self._last_speech_time[phrase] = now

        # Keep only the latest phrase so speech never lags behind older events
        while True:
            try:
                self._queue.put_nowait(phrase)
                break
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                except queue.Empty:
                    break

    def _ensure_synth_process(self) -> Optional[subprocess.Popen]:
        """Keep one pre-warmed Windows SAPI PowerShell process alive for instant speech."""
        if self._synth_proc is not None and self._synth_proc.poll() is None:
            return self._synth_proc

        try:
            init_cmd = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.Rate = {self.speech_rate}; "
                "while (($line = [Console]::In.ReadLine()) -ne $null) { "
                "  if ($line -eq '__EXIT__') { break } "
                "  if ($line.Length -gt 0) { $s.SpeakAsyncCancelAll(); [void]$s.SpeakAsync($line) } "
                "}"
            )
            self._synth_proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", init_cmd],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return self._synth_proc
        except Exception as exc:
            logger.debug("Could not start persistent SAPI synthesizer: %s", exc)
            self._synth_proc = None
            return None

    def _speech_worker(self) -> None:
        """Background thread streaming phrases directly into the warm SAPI session."""
        # Pre-warm immediately on startup so even the VERY FIRST click speaks instantly!
        if self.enabled:
            self._ensure_synth_process()

        while self._is_running:
            try:
                phrase = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                clean = phrase.replace("\r", " ").replace("\n", " ").replace("'", "").replace('"', "").strip()
                if not clean:
                    continue
                proc = self._ensure_synth_process()
                if proc is not None and proc.stdin is not None:
                    proc.stdin.write(clean + "\n")
                    proc.stdin.flush()
            except Exception as exc:
                logger.debug("Voice synthesis write error (will restart synth): %s", exc)
                self._stop_synth_process()
            finally:
                self._queue.task_done()

        self._stop_synth_process()

    def _stop_synth_process(self) -> None:
        proc = self._synth_proc
        self._synth_proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None and proc.poll() is None:
                proc.stdin.write("__EXIT__\n")
                proc.stdin.flush()
                proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def shutdown(self) -> None:
        """Cleanly terminate worker thread and persistent synthesizer."""
        self._is_running = False
        self._stop_synth_process()


# Convenient helper functions
def announce_single_click() -> None:
    VoiceAnnouncer.get_instance().speak("Single Click", min_interval_s=0.6)


def announce_double_click() -> None:
    VoiceAnnouncer.get_instance().speak("Double Click", min_interval_s=0.6)


def announce_scroll_up() -> None:
    VoiceAnnouncer.get_instance().speak("Scroll Up", min_interval_s=2.0)


def announce_scroll_down() -> None:
    VoiceAnnouncer.get_instance().speak("Scroll Down", min_interval_s=2.0)
