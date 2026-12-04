"""Aligned pose + audio features for one video segment (paper, Section 3).

For each segment [start, end) the 30 sample times are spaced evenly:
    t_i = start + (i + 0.5) * (end - start) / 30,   i = 0..29
At each t_i the visual branch reads the nearest video frame and runs
YOLOv8-Pose on it (Eq. 1), and the audio branch averages the MFCC frames
that fall inside the window of width (end - start) / 30 centred on t_i
(Eq. 2). Both come from the same video file, so the 51 pose values and the
40 MFCC values at step i describe the same moment (Eq. 3).
"""
from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, field

import cv2
import librosa
import numpy as np

from . import config as C


# ---------------------------------------------------------------- timing ---

def segment_windows(duration: float,
                    segment_seconds: float = C.SEGMENT_SECONDS,
                    max_segments: int | None = C.MAX_SEGMENTS_PER_VIDEO,
                    stride: float | None = C.SEGMENT_STRIDE_SECONDS) -> list[tuple[float, float]]:
    """Fixed-length segments starting every `stride` seconds (stride equal to
    segment_seconds, or None, gives non-overlapping segments). A video shorter
    than one segment gives a single segment covering the whole video."""
    if duration <= 0:
        return []
    if duration <= segment_seconds:
        return [(0.0, duration)]
    stride = stride or segment_seconds
    n = int((duration - segment_seconds) / stride + 1e-6) + 1
    if max_segments:
        n = min(n, max_segments)
    return [(k * stride, k * stride + segment_seconds) for k in range(n)]


def sample_times(start: float, end: float, steps: int = C.TIME_STEPS) -> np.ndarray:
    step = (end - start) / steps
    return start + (np.arange(steps) + 0.5) * step


def video_info(path: str) -> tuple[float, int, float]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not fps or fps != fps or fps <= 0:   # 0 or NaN
        fps = 30.0
    duration = count / fps if count > 0 else 0.0
    return fps, count, duration


def read_frames_at(path: str, times: np.ndarray, fps: float) -> list[np.ndarray]:
    """Read the frame nearest each requested time, reading the file once in
    order (seeking is unreliable on many of the dataset's codecs)."""
    wanted = np.round(np.asarray(times) * fps).astype(int)
    last_needed = int(wanted.max())
    cap = cv2.VideoCapture(path)
    frames: dict[int, np.ndarray] = {}
    idx, last = 0, None
    targets = set(wanted.tolist())
    while idx <= last_needed:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in targets:
            frames[idx] = frame
        last = frame
        idx += 1
    cap.release()
    if last is None:
        raise IOError(f"No frames could be read from: {path}")
    # A container that reports more frames than it holds: reuse the last frame.
    return [frames.get(int(i), last) for i in wanted]


# ------------------------------------------------------------ visual branch ---

class PoseExtractor:
    """YOLOv8-Pose -> 17 keypoints x (x, y, confidence) per frame (Eq. 1).

    x and y are normalised to [0, 1] by the frame width and height, so the
    features do not depend on the video's resolution. When several people are
    detected, the one with the largest bounding box is used; when nobody is
    detected the step is all zeros.
    """

    def __init__(self, checkpoint: str | None = None, device: str | None = None):
        from ultralytics import YOLO
        self.checkpoint = str(checkpoint or C.POSE_CHECKPOINT)
        self.model = YOLO(self.checkpoint)
        self.device = device

    def keypoints_from_result(self, result) -> np.ndarray:
        kp = result.keypoints
        if kp is None or kp.xyn is None or len(kp.xyn) == 0:
            return np.zeros(C.POSE_FEATURES, dtype=np.float32)
        person = 0
        if result.boxes is not None and len(result.boxes) > 1:
            wh = result.boxes.xywh[:, 2:4].cpu().numpy()
            person = int(np.argmax(wh[:, 0] * wh[:, 1]))
        xy = kp.xyn[person].cpu().numpy()                       # (17, 2)
        conf = (kp.conf[person].cpu().numpy() if kp.conf is not None
                else np.ones(C.NUM_KEYPOINTS, dtype=np.float32))
        return np.concatenate([xy, conf[:, None]], axis=1).reshape(-1).astype(np.float32)

    def __call__(self, frames: list[np.ndarray]) -> np.ndarray:
        results = self.model(frames, imgsz=C.POSE_IMG_SIZE, verbose=False, device=self.device)
        return np.stack([self.keypoints_from_result(r) for r in results])   # (T, 51)


# ------------------------------------------------------------- audio branch ---

def load_audio(path: str, sr: int = C.SAMPLE_RATE) -> np.ndarray | None:
    """Decode a file's audio track to mono float32 at `sr` with ffmpeg.
    Returns None when the file has no audio stream."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", path,
           "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False)
    except FileNotFoundError as e:
        raise RuntimeError("ffmpeg was not found on PATH; it is needed to read audio") from e
    if proc.returncode != 0 or not proc.stdout:
        return None
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def audio_sequence(audio: np.ndarray | None, start: float, end: float,
                   steps: int = C.TIME_STEPS, sr: int = C.SAMPLE_RATE) -> tuple[np.ndarray, bool]:
    """40 MFCCs at each of the 30 sample times of [start, end) (Eq. 2).

    Returns (features of shape (30, 40), has_audio). has_audio is False when
    the file has no audio track or the segment is silent; the features are
    then zeros, and those samples are left out of audio and multimodal
    training (see dataset.py for why).
    """
    zeros = np.zeros((steps, C.N_MFCC), dtype=np.float32)
    if audio is None:
        return zeros, False
    a, b = int(round(start * sr)), int(round(end * sr))
    seg = audio[a:b]
    if seg.size < C.N_FFT or float(np.sqrt(np.mean(seg ** 2))) < C.SILENCE_RMS:
        return zeros, False

    mfcc = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=C.N_MFCC,
                                n_fft=C.N_FFT, hop_length=C.HOP_LENGTH)   # (40, F)
    frame_t = librosa.frames_to_time(np.arange(mfcc.shape[1]), sr=sr, hop_length=C.HOP_LENGTH)
    half = (end - start) / steps / 2
    centres = sample_times(0.0, end - start, steps)
    out = np.empty((steps, C.N_MFCC), dtype=np.float32)
    for i, t in enumerate(centres):
        inside = np.where(np.abs(frame_t - t) <= half)[0]
        if inside.size == 0:
            inside = [int(np.argmin(np.abs(frame_t - t)))]
        out[i] = mfcc[:, inside].mean(axis=1)
    return out, True


# ------------------------------------------------------------- one segment ---

@dataclass
class Segment:
    start: float
    end: float
    pose: np.ndarray            # (30, 51)
    audio: np.ndarray           # (30, 40)
    has_audio: bool
    timing_ms: dict = field(default_factory=dict)

    @property
    def fused(self) -> np.ndarray:  # (30, 91), Eq. 3-4
        return np.concatenate([self.pose, self.audio], axis=1)


def audio_summary(seq: np.ndarray) -> np.ndarray:
    """Fixed-length summary of (n, 30, 40) MFCC sequences for the audio page's
    random forest: per-coefficient mean, std, min, max and mean absolute change."""
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim == 2:
        seq = seq[None]
    change = np.abs(np.diff(seq, axis=1)).mean(axis=1)
    return np.concatenate([seq.mean(1), seq.std(1), seq.min(1), seq.max(1), change], axis=1)


def extract_segments(path: str, pose: PoseExtractor,
                     segment_seconds: float = C.SEGMENT_SECONDS,
                     max_segments: int | None = C.MAX_SEGMENTS_PER_VIDEO,
                     stride: float | None = C.SEGMENT_STRIDE_SECONDS,
                     pose_batch: int = 16) -> list[Segment]:
    """All segments of one video, with the time each branch took.

    Overlapping segments share sample times (with a 0.5 s stride and 0.1 s
    spacing between steps they fall on the same grid), so each needed frame
    is read and run through YOLOv8-Pose only once. pose_ms is the pose time
    shared out evenly over the segments."""
    fps, _, duration = video_info(path)
    t0 = time.perf_counter()
    audio = load_audio(path)
    audio_load_ms = (time.perf_counter() - t0) * 1000

    windows = segment_windows(duration, segment_seconds, max_segments, stride)
    if not windows:
        return []
    seg_idx = [np.round(sample_times(s, e) * fps).astype(int) for s, e in windows]

    t0 = time.perf_counter()
    unique = np.unique(np.concatenate(seg_idx))
    frames = read_frames_at(path, unique / fps, fps)
    kps = np.concatenate([pose(frames[i:i + pose_batch]) for i in range(0, len(frames), pose_batch)])
    row = {int(f): k for k, f in enumerate(unique)}
    pose_ms = (time.perf_counter() - t0) * 1000 / len(windows)

    segments = []
    for (start, end), idx in zip(windows, seg_idx):
        pose_feats = kps[[row[int(i)] for i in idx]]
        t0 = time.perf_counter()
        audio_feats, has_audio = audio_sequence(audio, start, end)
        audio_ms = (time.perf_counter() - t0) * 1000 + (audio_load_ms if not segments else 0.0)
        segments.append(Segment(start, end, pose_feats, audio_feats, has_audio,
                                {"pose_ms": pose_ms, "audio_ms": audio_ms}))
    return segments
