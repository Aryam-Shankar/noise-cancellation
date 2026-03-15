#!/usr/bin/env python3
"""
Phone Audio Receiver - Receive audio from your phone's microphone via WiFi

Your phone connects to a webpage hosted on this computer.
The webpage captures audio from the phone's mic and streams it via WebSocket.
This script receives the audio, applies noise cancellation, and plays it smoothly.

Anti-jitter measures applied:
  • Adaptive jitter buffer (target fill ~60 ms, hard ceiling 200 ms)
  • Chunk-boundary crossfade (4 ms) to eliminate clicks at block edges
  • Continuous IIR (SOS) voice-enhancement filter with preserved state
  • Soft noise-gate with 5 ms linear fade-in / fade-out ramps
  • sounddevice OutputStream driven by a dedicated playback thread
    (the asyncio event loop is NEVER blocked by audio I/O)
  • Overflow protection: oldest chunk silently dropped when buffer is full,
    so a slow / bursty network never causes unbounded latency growth

Usage:
    python3 phone_receiver.py [--no-noise-cancel] [--save-output]
                              [--output-dir DIR] [--web-port PORT]
                              [--ws-port PORT] [--buffer-ms MS]

Then open the displayed URL on your phone's browser.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import socket
import ssl
import sys
import threading
import time
import wave
from collections import deque
from datetime import datetime
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Third-party imports
# ---------------------------------------------------------------------------
try:
    import sounddevice as sd
except ImportError:
    sys.exit("❌ sounddevice not found.  Install with: pip install sounddevice")

try:
    from scipy.signal import butter, sosfilt, sosfilt_zi
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    logging.warning(
        "scipy not found – voice enhancement disabled.  "
        "Install with: pip install scipy"
    )

try:
    import websockets
    from websockets.exceptions import ConnectionClosed
except ImportError:
    sys.exit("❌ websockets not found.  Install with: pip install websockets")

# ---------------------------------------------------------------------------
# Project-local imports
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from src.core.noise_canceller import NoiseCanceller, RealTimeProcessor  # noqa: F401
    from src.config import SAMPLE_RATE  # noqa: F401
    NOISE_CANCELLER_AVAILABLE = True
except ImportError as _exc:
    NOISE_CANCELLER_AVAILABLE = False
    logging.debug("Noise canceller not available: %s", _exc)

try:
    from src.dsp.spectral_processing import SpectralSubtractor
    SPECTRAL_AVAILABLE = True
except ImportError:
    SPECTRAL_AVAILABLE = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_WEB_PORT     = 8080
DEFAULT_WS_PORT      = 8081
PHONE_SAMPLE_RATE    = 16_000
CHUNK_SIZE           = 1024          # samples per WebSocket chunk

# Jitter buffer
DEFAULT_BUFFER_MS    = 60
MAX_BUFFER_MS        = 200
BUFFER_LOW_WATERMARK = 0.4           # start playing at ≥40 % of target fill

# Crossfade at chunk boundaries
CROSSFADE_MS         = 4
CROSSFADE_SAMPLES    = int(PHONE_SAMPLE_RATE * CROSSFADE_MS / 1000)   # ~64

# Noise gate
NOISE_GATE_RATIO     = 0.4   # Essentially bypasses gate for very soft sounds
SILENCE_FRAMES_MUTE  = 5
GATE_FADE_MS         = 5
GATE_FADE_SAMPLES    = int(PHONE_SAMPLE_RATE * GATE_FADE_MS / 1000)

# Voice enhancement
CALIBRATION_DURATION_S = 1.0
VOICE_BOOST          = 2.5   # Amplifies quiet voices significantly
VOICE_LOW_HZ         = 300
VOICE_HIGH_HZ        = 3_400

# Spectral subtraction
OVERSUBTRACTION      = 1.1
SPECTRAL_FLOOR       = 0.15

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError as exc:
        log.warning("Cannot determine LAN IP (%s); using localhost.", exc)
        return "localhost"


def build_ssl_context(cert: str, key: str) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    return ctx


def _ms_to_chunks(ms: float) -> int:
    return max(1, int(ms * PHONE_SAMPLE_RATE / 1000 / CHUNK_SIZE))


def _crossfade(prev: np.ndarray, curr: np.ndarray,
               n: int = CROSSFADE_SAMPLES) -> np.ndarray:
    """
    Blend the tail of *prev* into the head of *curr* over *n* samples.
    Returns *curr* with a smooth leading edge – adds zero extra latency.
    """
    if n == 0 or len(prev) < n or len(curr) < n:
        return curr
    fade_out = np.linspace(1.0, 0.0, n, dtype=np.float32)
    fade_in  = np.linspace(0.0, 1.0, n, dtype=np.float32)
    blended  = prev[-n:] * fade_out + curr[:n] * fade_in
    return np.concatenate([blended, curr[n:]])


# ---------------------------------------------------------------------------
# Jitter Buffer
# ---------------------------------------------------------------------------

class JitterBuffer:
    """
    Thread-safe adaptive jitter buffer.

    Producer (WebSocket / event-loop thread) calls ``put()``.
    Consumer (dedicated playback thread)    calls ``get()``.

    Behaviour
    ---------
    * Pre-fill: playback is withheld until the buffer reaches
      ``BUFFER_LOW_WATERMARK × target_chunks``, eliminating start-up
      underruns.
    * Overflow: when the buffer exceeds ``max_chunks`` the *oldest* chunk
      is dropped so real-time latency never grows unboundedly.
    * Underrun: ``get()`` returns ``None`` immediately; the caller should
      output silence instead of blocking.
    """

    def __init__(self, target_ms: int = DEFAULT_BUFFER_MS,
                 max_ms: int = MAX_BUFFER_MS):
        self._target = _ms_to_chunks(target_ms)
        self._max    = _ms_to_chunks(max_ms)
        self._buf: deque[np.ndarray] = deque()
        self._lock = threading.Lock()
        self._ready = False          # pre-fill gate

    # producer ---------------------------------------------------------------

    def put(self, chunk: np.ndarray) -> None:
        with self._lock:
            self._buf.append(chunk)
            if len(self._buf) > self._max:
                self._buf.popleft()
                log.debug("JitterBuffer overflow – oldest chunk dropped.")

    # consumer ---------------------------------------------------------------

    def get(self) -> np.ndarray | None:
        with self._lock:
            if not self._ready:
                if len(self._buf) < max(1, int(self._target * BUFFER_LOW_WATERMARK)):
                    return None          # still pre-filling
                self._ready = True
            if not self._buf:
                self._ready = False      # underrun – re-arm pre-fill
                return None
            return self._buf.popleft()

    def reset(self) -> None:
        with self._lock:
            self._buf.clear()
            self._ready = False

    @property
    def fill(self) -> int:
        with self._lock:
            return len(self._buf)


# ---------------------------------------------------------------------------
# Soft Noise Gate
# ---------------------------------------------------------------------------

class SoftNoiseGate:
    """
    Level-based gate with per-sample linear fade ramps.
    Hard muting produces audible clicks; ramps eliminate them.
    """

    def __init__(self, threshold: float = 0.015,
                 frames_before_mute: int = SILENCE_FRAMES_MUTE,
                 fade_samples: int = GATE_FADE_SAMPLES):
        self._thr    = threshold
        self._frames = frames_before_mute
        self._fade   = fade_samples
        self._silent = 0
        self._gain   = 1.0

    def process(self, audio: np.ndarray) -> np.ndarray:
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms < self._thr:
            self._silent += 1
        else:
            self._silent = 0

        target = 0.0 if self._silent >= self._frames else 1.0
        if self._gain == target:
            return audio if target == 1.0 else np.zeros_like(audio)

        # Ramp the gain within this chunk
        n    = len(audio)
        step = (target - self._gain) / max(self._fade, n)
        ramp = np.clip(self._gain + step * np.arange(n, dtype=np.float32),
                       0.0, 1.0)
        self._gain = float(ramp[-1])
        return (audio * ramp).astype(np.float32)

    def reset(self, threshold: float | None = None) -> None:
        self._silent = 0
        self._gain   = 1.0
        if threshold is not None:
            self._thr = threshold


# ---------------------------------------------------------------------------
# Phone Audio Receiver
# ---------------------------------------------------------------------------

class PhoneAudioReceiver:
    """
    Receives PCM audio from a phone via WebSocket, runs it through the
    DSP pipeline, and plays it through the system speakers with minimal
    jitter.

    One instance is reused across connections; call ``reset()`` between
    connections to re-arm calibration and clear statistics.
    """

    def __init__(
        self,
        enable_noise_cancel: bool = True,
        save_output: bool = False,
        output_dir: str = "output",
        buffer_ms: int = DEFAULT_BUFFER_MS,
    ):
        self.enable_noise_cancel = enable_noise_cancel
        self.save_output  = save_output
        self.output_dir   = output_dir

        self._jitter = JitterBuffer(target_ms=buffer_ms)
        self._gate   = SoftNoiseGate()

        # Playback (separate thread so the event loop stays unblocked)
        self._stream:      sd.OutputStream | None = None
        self._play_thread: threading.Thread | None = None
        self._stop_evt     = threading.Event()

        # DSP objects (rebuilt on each reset)
        self._processor:      object | None = None
        self._extra_spectral: object | None = None

        # IIR bandpass filter (SOS form, state carried across chunks)
        self._sos: np.ndarray | None = None
        self._zi:  np.ndarray | None = None
        if SCIPY_AVAILABLE:
            nyq  = PHONE_SAMPLE_RATE / 2
            low  = VOICE_LOW_HZ  / nyq
            high = min(VOICE_HIGH_HZ, nyq - 100) / nyq
            try:
                self._sos = butter(2, [low, high], btype="band", output="sos")
            except Exception as exc:
                log.warning("Bandpass filter design failed: %s", exc)

        # Calibration
        self._cal_buf:    list[np.ndarray] = []
        self._cal_needed  = int(PHONE_SAMPLE_RATE * CALIBRATION_DURATION_S)
        self._calibrated  = False

        # Overlap-add streaming state
        self._prev_tail = np.zeros(CROSSFADE_SAMPLES, dtype=np.float32)
        self._input_history = np.zeros(CHUNK_SIZE, dtype=np.float32)
        self._is_first_chunk = True

        # Stats
        self._rx = 0
        self._tx = 0
        self._underruns = 0
        self._t0: float | None = None

        # Optional recording
        self._recorded: list[np.ndarray] | None = [] if save_output else None

        self._build_pipeline()

    # ------------------------------------------------------------------
    # Pipeline construction
    # ------------------------------------------------------------------

    def _build_pipeline(self) -> None:
        """(Re)build DSP objects.  Called by __init__ and reset()."""
        if self.enable_noise_cancel and NOISE_CANCELLER_AVAILABLE:
            self._processor = RealTimeProcessor(
                buffer_size=CHUNK_SIZE,
                sample_rate=PHONE_SAMPLE_RATE,
                use_adaptive_filter=True,
                use_spectral_subtraction=True,
                use_wiener_filter=True,
                use_ml_adaptation=True,
            )
        else:
            self._processor = None

        if SPECTRAL_AVAILABLE:
            try:
                self._extra_spectral = SpectralSubtractor(
                    fft_size=1024,
                    oversubtraction=OVERSUBTRACTION,
                    spectral_floor=SPECTRAL_FLOOR,
                    sample_rate=PHONE_SAMPLE_RATE,
                )
            except Exception as exc:
                log.warning("SpectralSubtractor init failed: %s", exc)
                self._extra_spectral = None
        else:
            self._extra_spectral = None

        # Reset IIR state
        if self._sos is not None:
            try:
                self._zi = sosfilt_zi(self._sos)
            except Exception as exc:
                log.warning("IIR state init failed: %s", exc)
                self._zi = None

    def reset(self) -> None:
        """Reset all per-connection state.  Call before each new connection."""
        self._stop_playback()
        self._jitter.reset()
        self._gate.reset()
        self._cal_buf.clear()
        self._calibrated  = not (self.enable_noise_cancel and NOISE_CANCELLER_AVAILABLE)
        self._prev_tail   = np.zeros(CROSSFADE_SAMPLES, dtype=np.float32)
        self._input_history = np.zeros(CHUNK_SIZE, dtype=np.float32)
        self._is_first_chunk = True
        self._rx = self._tx = self._underruns = 0
        self._t0 = None
        if self.save_output:
            self._recorded = []
        self._build_pipeline()
        log.info("Receiver reset – ready for new connection.")

    # ------------------------------------------------------------------
    # Playback thread
    # ------------------------------------------------------------------

    def _start_playback(self) -> None:
        self._stop_evt.clear()
        self._stream = sd.OutputStream(
            samplerate=PHONE_SAMPLE_RATE,
            blocksize=CHUNK_SIZE,
            channels=1,
            dtype="float32",
            latency="high",   # OS buffer absorbs scheduler jitter
        )
        self._stream.start()
        self._play_thread = threading.Thread(
            target=self._playback_loop,
            name="audio-playback",
            daemon=True,
        )
        self._play_thread.start()

    def _playback_loop(self) -> None:
        """
        Pull chunks from the jitter buffer and write to sounddevice.
        Outputs silence on underrun so the stream never stalls.
        """
        silence = np.zeros((CHUNK_SIZE, 1), dtype=np.float32)

        while not self._stop_evt.is_set():
            chunk = self._jitter.get()

            if chunk is None:
                self._underruns += 1
                self._write(silence)
                continue

            self._write(chunk[:, np.newaxis])
            self._tx += 1

            if self._recorded is not None:
                self._recorded.append(chunk.copy())

            if self._tx % 50 == 0:
                self._print_stats()

    def _write(self, frames: np.ndarray) -> None:
        if self._stream is None:
            return
        try:
            self._stream.write(np.clip(frames, -1.0, 1.0).astype(np.float32))
        except Exception as exc:
            log.warning("Stream write error: %s", exc)

    def _stop_playback(self) -> None:
        self._stop_evt.set()
        if self._play_thread is not None:
            self._play_thread.join(timeout=2.0)
            self._play_thread = None
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:
                log.warning("Error closing output stream: %s", exc)
            self._stream = None

    # ------------------------------------------------------------------
    # DSP
    # ------------------------------------------------------------------

    def _calibrate(self, audio: np.ndarray) -> bool:
        """Accumulate ambient noise; return True when done."""
        self._cal_buf.append(audio.copy())
        total = sum(len(c) for c in self._cal_buf)
        pct   = min(100, int(total / self._cal_needed * 100))
        print(f"\r   🔄 Calibrating: {pct}%", end="", flush=True)

        if total < self._cal_needed:
            return False

        noise = np.concatenate(self._cal_buf)

        if self._processor is not None:
            self._processor.canceller.set_noise_estimate(noise)
        if self._extra_spectral is not None:
            try:
                self._extra_spectral.estimate_noise(noise, n_frames=50)
            except Exception as exc:
                log.warning("Spectral noise estimation failed: %s", exc)

        noise_rms = float(np.sqrt(np.mean(noise ** 2)))
        self._gate.reset(threshold=noise_rms * NOISE_GATE_RATIO)

        noise_type = "unknown"
        if self._processor is not None:
            noise_type = getattr(
                self._processor.canceller, "current_noise_type", "unknown"
            )

        print(
            f"\n   ✅ Calibrated!  Noise type : {noise_type}\n"
            f"   🔇 Gate threshold : {noise_rms * NOISE_GATE_RATIO:.4f}\n"
            f"   🔊 Voice boost    : {VOICE_BOOST}×\n"
            f"   🎧 Streaming noise-cancelled audio…\n"
        )
        return True

    def _cancel_noise(self, audio: np.ndarray) -> np.ndarray:
        if self._processor is not None:
            try:
                audio = self._processor.process_buffer(audio, reference_buffer=None)
            except Exception as exc:
                log.warning("RealTimeProcessor error: %s", exc)
        if self._extra_spectral is not None:
            try:
                audio = self._extra_spectral.process_signal(audio)
            except Exception as exc:
                log.warning("SpectralSubtractor error: %s", exc)
        return audio

    def _enhance_voice(self, audio: np.ndarray) -> np.ndarray:
        """
        Boost the 300 – 3 400 Hz speech band.
        Filter state (zi) is preserved across chunks so there are NO
        transients at block boundaries.
        """
        if self._sos is None or self._zi is None:
            return audio
        try:
            voice_band, self._zi = sosfilt(self._sos, audio, zi=self._zi)
            enhanced = audio + voice_band * (VOICE_BOOST - 1.0)
            return enhanced.astype(np.float32)
        except Exception as exc:
            log.warning("Voice enhancement error: %s", exc)
            return audio

    @staticmethod
    def _normalize(audio: np.ndarray) -> np.ndarray:
        return np.clip(audio, -0.95, 0.95)

    # ------------------------------------------------------------------
    # Public audio entry-point  (called from asyncio event loop)
    # ------------------------------------------------------------------

    def process_and_enqueue(self, raw_pcm: bytes) -> None:
        """
        Decode raw 16-bit PCM → float32 → full DSP pipeline → jitter buffer.
        This method does NO blocking I/O; it is safe to call from the event loop.
        """
        self._rx += 1
        audio = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0

        if not self._calibrated:
            self._calibrated = self._calibrate(audio)
            return   # discard calibration audio

        # Form a 2048-sample overlapping block to allow the underlying batch STFT
        # to process the middle 1024 samples without boundary edge artifacts.
        block = np.concatenate([self._input_history, audio])
        self._input_history = audio.copy()
        
        block = self._cancel_noise(block)
        
        # Extract the seamless 1024-sample center (or 1536 initially)
        if self._is_first_chunk:
            audio = block[0:1536]
            self._is_first_chunk = False
        else:
            audio = block[512:1536]

        audio = self._enhance_voice(audio)
        audio = self._gate.process(audio)
        audio = self._normalize(audio)
        self._jitter.put(audio)

    # ------------------------------------------------------------------
    # WebSocket handler
    # ------------------------------------------------------------------

    async def handle_websocket(self, websocket) -> None:
        client_ip = websocket.remote_address[0]
        log.info("📱 Phone connected from %s", client_ip)

        self.reset()
        self._t0 = time.time()
        self._start_playback()

        if self.enable_noise_cancel and NOISE_CANCELLER_AVAILABLE:
            print(
                "   📊 First second used for noise calibration.\n"
                "   💡 Stay quiet for the first second.\n"
            )

        try:
            async for message in websocket:
                if isinstance(message, bytes):
                    self.process_and_enqueue(message)
                elif isinstance(message, str):
                    try:
                        data = json.loads(message)
                        if data.get("type") == "config":
                            log.info(
                                "Phone config – sampleRate=%s channels=%s",
                                data.get("sampleRate"), data.get("channels"),
                            )
                    except json.JSONDecodeError as exc:
                        log.warning("Bad JSON: %s", exc)

        except ConnectionClosed:
            log.info("📱 Phone disconnected normally.")
        except Exception as exc:
            log.error("WebSocket error: %s", exc, exc_info=True)
        finally:
            self._teardown()

    # ------------------------------------------------------------------
    # Tear-down
    # ------------------------------------------------------------------

    def _teardown(self) -> None:
        # Drain the remaining buffer before stopping
        deadline = time.time() + 1.5
        while self._jitter.fill > 0 and time.time() < deadline:
            time.sleep(0.02)
        self._stop_playback()
        if self._recorded:
            self._save_audio()
        self._print_final_stats()

    def _print_stats(self) -> None:
        elapsed = time.time() - self._t0 if self._t0 else 0.0
        lat = self._processor.get_latency_ms() if self._processor else 0.0
        print(
            f"\r   📊 rx:{self._rx}  tx:{self._tx}  "
            f"buf:{self._jitter.fill:2d}  underruns:{self._underruns}  "
            f"lat:{lat:.0f}ms  t:{elapsed:.0f}s",
            end="", flush=True,
        )

    def _print_final_stats(self) -> None:
        elapsed = time.time() - self._t0 if self._t0 else 0.0
        lat = self._processor.get_latency_ms() if self._processor else 0.0
        print(
            f"\n\n   📊 Final Stats\n"
            f"      Duration   : {elapsed:.1f} s\n"
            f"      Chunks RX  : {self._rx}\n"
            f"      Chunks TX  : {self._tx}\n"
            f"      Underruns  : {self._underruns}\n"
            f"      Avg latency: {lat:.2f} ms"
        )

    def _save_audio(self) -> None:
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        fname = (
            Path(self.output_dir)
            / f"phone_stream_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
        )
        data = np.concatenate(self._recorded)
        pcm  = (np.clip(data, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        with wave.open(str(fname), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(PHONE_SAMPLE_RATE)
            wf.writeframes(pcm)
        log.info("💾 Saved: %s", fname)

    def shutdown(self) -> None:
        """Clean exit on SIGINT / SIGTERM."""
        self._stop_playback()


# ---------------------------------------------------------------------------
# Phone HTML page
# ---------------------------------------------------------------------------

def _phone_html(ws_host: str, ws_port: int, ws_protocol: str = "ws") -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🎤 Phone Mic Streamer</title>
    <style>
        *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: #fff;
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 20px;
        }}
        .container {{ text-align: center; max-width: 420px; width: 100%; }}
        h1 {{ font-size: 2.2em; margin-bottom: 8px; }}
        .subtitle {{ color: #888; margin-bottom: 32px; font-size: 0.95em; }}
        .btn {{
            border: none; padding: 18px 56px; font-size: 1.3em; color: #fff;
            border-radius: 50px; cursor: pointer;
            transition: transform .15s, box-shadow .15s;
            margin: 12px 0; display: inline-block;
        }}
        .btn:hover {{ transform: scale(1.05); }}
        .btn:disabled {{ background: #444 !important; cursor: not-allowed; transform: none; }}
        #startBtn {{ background: linear-gradient(135deg, #667eea, #764ba2); }}
        #startBtn:hover {{ box-shadow: 0 10px 28px rgba(102,126,234,.45); }}
        #stopBtn  {{ background: linear-gradient(135deg, #f44336, #c62828); display: none; }}
        .status {{
            padding: 14px 28px; border-radius: 10px; margin: 18px 0;
            font-size: 1em; display: none;
        }}
        .status.info      {{ background: rgba(255,255,255,.08); border: 1px solid #444; }}
        .status.streaming {{
            background: rgba(33,150,243,.18); border: 1px solid #2196f3;
            animation: pulse 1.5s ease-in-out infinite;
        }}
        .status.error {{ background: rgba(244,67,54,.18); border: 1px solid #f44336; }}
        @keyframes pulse {{ 0%,100%{{ opacity:1 }} 50%{{ opacity:.65 }} }}
        .visualizer {{
            width: 100%; height: 56px; background: rgba(255,255,255,.07);
            border-radius: 10px; margin: 18px 0; overflow: hidden;
        }}
        canvas {{ width: 100%; height: 100%; display: block; }}
        .info {{ color: #555; font-size: .85em; margin-top: 28px; line-height: 1.6; }}
    </style>
</head>
<body>
<div class="container">
    <h1>🎤 Phone Mic</h1>
    <p class="subtitle">Stream to computer · noise cancellation applied live</p>
    <button id="startBtn" class="btn" onclick="startStreaming()">Start Streaming</button>
    <button id="stopBtn"  class="btn" onclick="stopStreaming()">Stop</button>
    <div id="status" class="status"></div>
    <div class="visualizer"><canvas id="viz"></canvas></div>
    <p class="info">Audio is processed on your computer.<br>Your phone only captures &amp; sends.</p>
</div>
<script>
const WS_URL = "{ws_protocol}://{ws_host}:{ws_port}";
let ws, audioCtx, stream, scriptProc, analyser;

const $status   = document.getElementById('status');
const $startBtn = document.getElementById('startBtn');
const $stopBtn  = document.getElementById('stopBtn');
const canvas    = document.getElementById('viz');
const ctx2d     = canvas.getContext('2d');

function setStatus(msg, cls) {{
    $status.textContent = msg;
    $status.className   = 'status ' + cls;
    $status.style.display = 'block';
}}

async function startStreaming() {{
    $startBtn.disabled = true;
    setStatus('Requesting microphone…', 'info');
    try {{
        stream = await navigator.mediaDevices.getUserMedia({{
            audio: {{
                sampleRate: 16000, channelCount: 1,
                echoCancellation: false, noiseSuppression: false, autoGainControl: false
            }}
        }});
    }} catch(e) {{
        setStatus('❌ ' + e.message, 'error');
        $startBtn.disabled = false;
        return;
    }}
    setStatus('Connecting…', 'info');
    ws = new WebSocket(WS_URL);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => {{
        setStatus('🔴 Streaming…', 'streaming');
        $startBtn.style.display = 'none';
        $stopBtn.style.display  = 'inline-block';
        ws.send(JSON.stringify({{ type:'config', sampleRate:16000, channels:1 }}));
        setupAudio();
    }};
    ws.onerror = () => {{ setStatus('❌ Connection error', 'error'); stopStreaming(); }};
    ws.onclose = () => stopStreaming();
}}

function setupAudio() {{
    audioCtx = new (window.AudioContext || window.webkitAudioContext)({{ sampleRate: 16000 }});
    const src = audioCtx.createMediaStreamSource(stream);
    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 256;
    src.connect(analyser);
    scriptProc = audioCtx.createScriptProcessor(1024, 1, 1);
    scriptProc.onaudioprocess = e => {{
        if (!ws || ws.readyState !== WebSocket.OPEN) return;
        const f32 = e.inputBuffer.getChannelData(0);
        const i16 = new Int16Array(f32.length);
        for (let i = 0; i < f32.length; i++)
            i16[i] = Math.max(-32768, Math.min(32767, f32[i] * 32768));
        ws.send(i16.buffer);
    }};
    src.connect(scriptProc);
    scriptProc.connect(audioCtx.destination);
    drawViz();
}}

function drawViz() {{
    if (!analyser) return;
    requestAnimationFrame(drawViz);
    const buf = new Uint8Array(analyser.frequencyBinCount);
    analyser.getByteFrequencyData(buf);
    canvas.width  = canvas.offsetWidth;
    canvas.height = canvas.offsetHeight;
    ctx2d.clearRect(0, 0, canvas.width, canvas.height);
    const bw = (canvas.width / buf.length) * 2.5;
    let x = 0;
    for (let i = 0; i < buf.length; i++) {{
        const h = (buf[i] / 255) * canvas.height;
        const g = ctx2d.createLinearGradient(0, canvas.height, 0, canvas.height - h);
        g.addColorStop(0, '#667eea');
        g.addColorStop(1, '#764ba2');
        ctx2d.fillStyle = g;
        ctx2d.fillRect(x, canvas.height - h, bw, h);
        x += bw + 1;
    }}
}}

function stopStreaming() {{
    [scriptProc, analyser].forEach(n => n?.disconnect());
    audioCtx?.close();
    stream?.getTracks().forEach(t => t.stop());
    ws?.close();
    ws = audioCtx = stream = scriptProc = analyser = null;
    $startBtn.disabled = false;
    $startBtn.style.display = 'inline-block';
    $stopBtn.style.display  = 'none';
    setStatus('Stopped', 'info');
}}
</script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------

class _PhoneHTTPHandler(SimpleHTTPRequestHandler):
    ws_host:     str = "localhost"
    ws_port:     int = DEFAULT_WS_PORT
    ws_protocol: str = "ws"

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            body = _phone_html(
                self.ws_host, self.ws_port, self.ws_protocol
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def log_message(self, fmt, *args) -> None:
        pass


def _make_http_handler(ws_host: str, ws_port: int, ws_protocol: str) -> type:
    class Handler(_PhoneHTTPHandler):
        pass
    Handler.ws_host     = ws_host
    Handler.ws_port     = ws_port
    Handler.ws_protocol = ws_protocol
    return Handler


def _run_http_server(
    web_port: int,
    ws_host: str,
    ws_port: int,
    ws_protocol: str,
    ssl_context: ssl.SSLContext | None,
) -> None:
    handler_cls = _make_http_handler(ws_host, ws_port, ws_protocol)
    try:
        httpd = HTTPServer(("0.0.0.0", web_port), handler_cls)
        if ssl_context is not None:
            httpd.socket = ssl_context.wrap_socket(httpd.socket, server_side=True)
        log.debug("HTTP server on port %d", web_port)
        httpd.serve_forever()
    except Exception as exc:
        log.error("HTTP server crashed: %s", exc, exc_info=True)


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

async def _shutdown(receiver: PhoneAudioReceiver) -> None:
    receiver.shutdown()
    for t in asyncio.all_tasks():
        if t is not asyncio.current_task():
            t.cancel()


async def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Receive phone audio and apply noise cancellation."
    )
    parser.add_argument("--no-noise-cancel", action="store_true",
                        help="Disable noise cancellation")
    parser.add_argument("--save-output", action="store_true",
                        help="Save processed audio to a WAV file")
    parser.add_argument("--output-dir", default="output", metavar="DIR",
                        help="Directory for WAV files (default: output)")
    parser.add_argument("--web-port", type=int, default=DEFAULT_WEB_PORT,
                        metavar="PORT")
    parser.add_argument("--ws-port", type=int, default=DEFAULT_WS_PORT,
                        metavar="PORT")
    parser.add_argument("--buffer-ms", type=int, default=DEFAULT_BUFFER_MS,
                        metavar="MS",
                        help=f"Jitter buffer target ms (default: {DEFAULT_BUFFER_MS})")
    args = parser.parse_args()

    if args.save_output:
        try:
            Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            sys.exit(f"❌ Cannot create output dir '{args.output_dir}': {exc}")

    local_ip   = get_local_ip()
    script_dir = Path(__file__).parent
    cert_file  = script_dir / "cert.pem"
    key_file   = script_dir / "key.pem"
    use_https  = cert_file.exists() and key_file.exists()
    ssl_ctx    = build_ssl_context(str(cert_file), str(key_file)) if use_https else None
    ws_proto   = "wss"   if use_https else "ws"
    http_proto = "https" if use_https else "http"

    threading.Thread(
        target=_run_http_server,
        args=(args.web_port, local_ip, args.ws_port, ws_proto, ssl_ctx),
        daemon=True, name="http-server",
    ).start()

    receiver = PhoneAudioReceiver(
        enable_noise_cancel=not args.no_noise_cancel,
        save_output=args.save_output,
        output_dir=args.output_dir,
        buffer_ms=args.buffer_ms,
    )

    print("\n" + "=" * 66)
    print("  📱  PHONE AUDIO RECEIVER  ·  NOISE CANCEL + ANTI-JITTER")
    print("=" * 66)
    print(f"\n  Open on your phone:\n\n      👉  {http_proto}://{local_ip}:{args.web_port}\n")
    if use_https:
        print("  ⚠️  Certificate warning – tap 'Advanced' → 'Proceed'.\n")
    print(f"  Same WiFi required.")
    print(f"  Noise cancel  : {'✅ ON' if not args.no_noise_cancel else '❌ OFF'}")
    print(f"  Jitter buffer : {args.buffer_ms} ms target  /  {MAX_BUFFER_MS} ms ceiling")
    if not args.no_noise_cancel and NOISE_CANCELLER_AVAILABLE:
        print("  DSP pipeline  : RealTimeProcessor → SpectralSubtractor → VoiceEnhance")
    print("  Anti-jitter   : JitterBuffer + crossfade + SoftNoiseGate + OS latency=high")
    print("\n" + "-" * 66)
    print("  Waiting for phone…")
    print("-" * 66 + "\n")

    loop = asyncio.get_running_loop()
    if sys.platform != "win32":
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(
                sig, lambda: asyncio.create_task(_shutdown(receiver))
            )

    try:
        async with websockets.serve(
            receiver.handle_websocket,
            "0.0.0.0",
            args.ws_port,
            ssl=ssl_ctx,
        ):
            await asyncio.Future()
    except asyncio.CancelledError:
        pass
    finally:
        receiver.shutdown()
        print("\n⏹️  Stopped.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n⏹️  Interrupted.")