"""Live, sliding-window detection: pose from a camera plus sound from a
microphone, fused exactly as in training.

The detector keeps the keypoints of the last SEGMENT_SECONDS of frames with
their timestamps. Every `predict_every` seconds it takes the window
[t0, t0 + span] they cover, picks the frames nearest the 30 sample times
used in training (so frame spacing matches whatever the camera's frame
rate), and asks the audio source for the sound recorded over the *same*
window. The 30 MFCC steps are computed from that sound with the training
code (features.audio_sequence), so pose step i and audio step i describe
the same moment (Eq. 3).

If the window has usable sound, the multimodal model (30 x 91) answers;
otherwise the pose-only model (30 x 51) does, as with uploaded videos.

Audio sources:
    MicrophoneStream   a live microphone, timestamped with time.time()
    FileAudio          a video's own soundtrack, for replaying recordings
                       through this same code (evaluate_live.py)
"""
from __future__ import annotations

import collections
import threading
import time
from dataclasses import dataclass

import numpy as np

from . import config as C
from .features import audio_sequence, sample_times


def violence_probability(entry, x: np.ndarray) -> float:
    """P(Violence) for one (30, F) sequence. predict_on_batch runs the
    compiled graph: about 4 ms, against about 200 ms for an eager model(x)."""
    model, norm = entry
    return float(model.predict_on_batch(norm(x[None]))[0, C.POSITIVE_CLASS])


# ------------------------------------------------------------ audio sources ---

class FileAudio:
    """A recording's soundtrack; times are seconds from the start of the file."""

    def __init__(self, audio: np.ndarray | None, sr: int = C.SAMPLE_RATE):
        self.audio, self.sr = audio, sr

    def window(self, t0: float, t1: float) -> np.ndarray | None:
        if self.audio is None:
            return None
        return self.audio[max(0, int(round(t0 * self.sr))):int(round(t1 * self.sr))]


class MicrophoneStream:
    """Records the default (or given) microphone into a ring buffer, mono at
    SAMPLE_RATE, and remembers the wall-clock time of the newest sample so a
    window can be cut out by time.time() values, like the camera frames."""

    def __init__(self, device=None, sr: int = C.SAMPLE_RATE, seconds: float = 2 * C.SEGMENT_SECONDS):
        self.device, self.sr = device, sr
        self.buf = np.zeros(int(seconds * sr), dtype=np.float32)
        self.total = 0                 # samples written since start
        self.t_last: float | None = None
        self.latency = 0.0
        self.error: str | None = None
        self._lock = threading.Lock()
        self._stream = None

    def start(self) -> bool:
        try:
            import sounddevice as sd
            self._stream = sd.InputStream(samplerate=self.sr, channels=1, dtype="float32",
                                          blocksize=int(self.sr * 0.05), device=self.device,
                                          callback=self._callback)
            self._stream.start()
            self.latency = float(self._stream.latency or 0.0)
            return True
        except Exception as e:   # no microphone, device busy, PortAudio missing
            self.error = str(e)
            self._stream = None
            return False

    def _callback(self, indata, frames, time_info, status):
        now = time.time()
        x = indata[:, 0]
        n, size = len(x), len(self.buf)
        with self._lock:
            i = self.total % size
            first = min(n, size - i)
            self.buf[i:i + first] = x[:first]
            if first < n:
                self.buf[:n - first] = x[first:]
            self.total += n
            # The newest sample reached the microphone `latency` seconds ago.
            self.t_last = now - self.latency

    def window(self, t0: float, t1: float) -> np.ndarray | None:
        with self._lock:
            if self.t_last is None:
                return None
            n = int(round((t1 - t0) * self.sr))
            end = self.total - int(round((self.t_last - t1) * self.sr))
            end = min(end, self.total)          # audio can trail video by one block
            start = end - n
            size = len(self.buf)
            if n <= 0 or start < max(0, self.total - size):
                return None
            idx = np.arange(start, end) % size
            return self.buf[idx].copy()

    def level(self, seconds: float = 0.3) -> float:
        """RMS of the most recent `seconds` of sound, for the on-screen meter."""
        if self.t_last is None:
            return 0.0
        w = self.window(self.t_last - seconds, self.t_last)
        return float(np.sqrt(np.mean(w ** 2))) if w is not None and w.size else 0.0

    def close(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


# ----------------------------------------------------------------- detector ---

@dataclass
class Prediction:
    t: float                    # time of the prediction (end of the window)
    window: tuple[float, float]
    p_video: float              # pose-only model
    p_multimodal: float | None  # pose + audio, None when the window had no usable sound
    audio_rms: float
    ms: float                   # audio features + model calls

    @property
    def probability(self) -> float:
        return self.p_multimodal if self.p_multimodal is not None else self.p_video

    @property
    def model(self) -> str:
        return "pose + audio" if self.p_multimodal is not None else "pose only"


class LiveDetector:
    def __init__(self, video_model, multimodal_model=None, audio_source=None,
                 predict_every: float = C.LIVE_PREDICT_EVERY, min_rms: float = C.SILENCE_RMS):
        self.video_model = video_model
        self.multimodal_model = multimodal_model
        self.audio_source = audio_source
        self.predict_every = predict_every
        self.min_rms = min_rms
        self.history: collections.deque = collections.deque()
        self.last_pred_t = -np.inf

    def warmup(self) -> None:
        """Run each model once so its first live prediction is not slowed by
        graph compilation (about a second for each model)."""
        violence_probability(self.video_model, np.zeros((C.TIME_STEPS, C.POSE_FEATURES), np.float32))
        if self.multimodal_model is not None:
            violence_probability(self.multimodal_model, np.zeros((C.TIME_STEPS, C.FUSED_FEATURES), np.float32))

    def add_keypoints(self, kp: np.ndarray, t: float) -> None:
        self.history.append((t, kp))
        while self.history and t - self.history[0][0] > C.SEGMENT_SECONDS:
            self.history.popleft()

    def maybe_predict(self, t: float) -> Prediction | None:
        if not self.history:
            return None
        t0 = self.history[0][0]
        span = t - t0
        if span < C.SEGMENT_SECONDS * 0.95 or t - self.last_pred_t < self.predict_every:
            return None
        self.last_pred_t = t
        started = time.perf_counter()

        ts = np.array([h[0] for h in self.history])
        kps = np.stack([h[1] for h in self.history])
        want = sample_times(t0, t0 + span)
        pose_seq = kps[[int(np.argmin(np.abs(ts - w))) for w in want]]
        p_video = violence_probability(self.video_model, pose_seq)

        p_mm, rms = None, 0.0
        if self.multimodal_model is not None and self.audio_source is not None:
            audio = self.audio_source.window(t0, t0 + span)
            if audio is not None and audio.size:
                rms = float(np.sqrt(np.mean(audio ** 2)))
                if rms >= self.min_rms:
                    feats, ok = audio_sequence(audio, 0.0, span)
                    if ok:
                        p_mm = violence_probability(self.multimodal_model,
                                                    np.concatenate([pose_seq, feats], axis=1))
        return Prediction(t, (t0, t0 + span), p_video, p_mm, rms,
                          (time.perf_counter() - started) * 1000)
