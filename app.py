"""Flask interface (paper, Sections 1 and 3): upload a video and detect.

    python app.py            then open http://127.0.0.1:5000

Uses exactly the same feature extraction as training (vds.features), so a
video is processed the same way here as in the experiments.

Which model answers:
    Video upload   multimodal model for segments with a soundtrack;
                   pose-only model (trained on all clips) for silent ones
    Audio upload   audio-only model
    Live webcam    camera + microphone over a sliding 3 s window (vds/live.py):
                   multimodal model while the microphone hears sound, pose-only
                   model when it is quiet, unavailable, or turned off (?audio=0)
An alert goes to the Discord webhook in DISCORD_WEBHOOK_URL (if set) when
the violence probability reaches config.ALERT_THRESHOLD.
"""
import os
import threading
import time
import uuid

import cv2
import numpy as np
import requests
from flask import Flask, Response, jsonify, render_template, request
from werkzeug.utils import secure_filename

from vds import config as C
from vds.dataset import Normalizer, model_paths
from vds.features import (PoseExtractor, audio_sequence, audio_summary, extract_segments, load_audio,
                          segment_windows)
from vds.live import LiveDetector, MicrophoneStream, violence_probability

MAX_UPLOAD_SEGMENTS = 20
UPLOAD_DIR = C.ROOT / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

_lock = threading.Lock()
_models = {}
_pose = None
_last_alert = 0.0


def get_pose():
    global _pose
    with _lock:
        if _pose is None:
            _pose = PoseExtractor()
        return _pose


def get_model(modality, subset):
    """(keras model, normalizer) or None when that model has not been trained."""
    key = (modality, subset)
    with _lock:
        if key not in _models:
            paths = model_paths(modality, subset)
            if paths["model"].exists():
                import tensorflow as tf
                _models[key] = (tf.keras.models.load_model(paths["model"]), Normalizer.load(paths["norm"]))
            else:
                _models[key] = None
        return _models[key]


def send_alert(probability, source, frame=None):
    global _last_alert
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url or probability < C.ALERT_THRESHOLD:
        return
    now = time.time()
    if now - _last_alert < C.ALERT_COOLDOWN_SECONDS:
        return
    _last_alert = now

    def _post():
        payload = {"content": f"Possible violence ({source}). Confidence {probability * 100:.1f}%. "
                              f"{time.ctime()}. Please review the footage."}
        try:
            if frame is not None:
                ok, jpg = cv2.imencode(".jpg", frame)
                requests.post(url, data=payload, files={"file": ("frame.jpg", jpg.tobytes(), "image/jpeg")},
                              timeout=10)
            else:
                requests.post(url, json=payload, timeout=10)
        except requests.RequestException as e:
            print(f"[alert] Discord request failed: {e}")
    threading.Thread(target=_post, daemon=True).start()


def save_upload(file):
    name = f"{uuid.uuid4().hex}_{secure_filename(file.filename) or 'upload'}"
    path = UPLOAD_DIR / name
    file.save(path)
    return path


def headline_results():
    """Numbers for the home page, read from results/ (None where a step has not been run)."""
    import json
    out = {}
    try:
        m = json.loads((C.ROOT / "results" / "metrics.json").read_text())
        mm = m.get("multimodal_audio", {})
        out["offline_acc"] = mm.get("accuracy")
        out["offline_f1"] = mm.get("f1")
    except (OSError, ValueError):
        pass
    try:
        live = json.loads((C.ROOT / "results" / "live_replay.json").read_text())
        out["live"] = live
    except (OSError, ValueError):
        pass
    try:
        a = json.loads((C.ROOT / "results" / "audio_page.json").read_text())
        out["audio_acc"] = a["test"]["clips_mean_of_windows"]["accuracy"]
    except (OSError, ValueError, KeyError):
        pass
    try:
        lat = json.loads((C.ROOT / "results" / "latency.json").read_text())
        out["latency"] = lat
    except (OSError, ValueError):
        pass
    return out


# The Next.js frontend (frontend/) runs on its own port and calls this app directly.
FRONTEND_ORIGINS = {o.strip() for o in os.environ.get(
    "FRONTEND_ORIGINS", "http://localhost:3100,http://127.0.0.1:3100").split(",") if o.strip()}


@app.after_request
def allow_frontend(resp):
    origin = request.headers.get("Origin")
    if origin in FRONTEND_ORIGINS:
        resp.headers["Access-Control-Allow-Origin"] = origin
        resp.headers["Vary"] = "Origin"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Accept, Content-Type"
    return resp


@app.route("/api/results")
def api_results():
    """Everything the frontend's results pages show, read from results/."""
    import json

    def load(name):
        try:
            return json.loads((C.ROOT / "results" / name).read_text())
        except (OSError, ValueError):
            return None
    return jsonify({"metrics": load("metrics.json"), "live": load("live_replay.json"),
                    "audio_page": load("audio_page.json"), "latency": load("latency.json"),
                    "alert_threshold": C.ALERT_THRESHOLD, "mic_min_rms": C.LIVE_MIC_MIN_RMS})


def wants_json():
    return request.accept_mimetypes.best == "application/json"


@app.route("/")
def index():
    return render_template("index.html", results=headline_results(), page="home")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "GET":
        return render_template("upload.html", page="upload")

    def fail(msg, code=400):
        if wants_json():
            return jsonify({"error": msg}), code
        return render_template("upload.html", page="upload", error=msg), code

    file = request.files.get("file")
    if not file or not file.filename:
        return fail("Choose a video file first.")
    path = save_upload(file)
    t0 = time.time()
    try:
        # Non-overlapping 3 s rows for the results (training uses a 0.5 s stride).
        segments = extract_segments(str(path), get_pose(), max_segments=MAX_UPLOAD_SEGMENTS,
                                    stride=C.SEGMENT_SECONDS)
    except Exception as e:
        return fail(f"Could not read the video: {e}")
    finally:
        path.unlink(missing_ok=True)
    if not segments:
        return fail("The video has no readable frames.")

    multimodal, video_only = get_model("multimodal", "audio"), get_model("video", "all")
    rows = []
    for s in segments:
        if s.has_audio and multimodal:
            p, used = violence_probability(multimodal, s.fused), "pose + audio"
        elif video_only:
            p, used = violence_probability(video_only, s.pose), "pose only"
        else:
            return fail("No trained model found. Run train.py first.", 503)
        rows.append({"start": s.start, "end": s.end, "p": round(float(p), 4), "prob": round(p * 100, 1),
                     "model": used, "violent": bool(p >= 0.5)})
    worst = max(rows, key=lambda r: r["p"])
    send_alert(worst["p"], f"uploaded video, {worst['start']:.0f}-{worst['end']:.0f} s")
    if wants_json():
        return jsonify({"windows": rows, "worst": worst, "seconds": round(time.time() - t0, 1),
                        "with_audio": sum(r["model"] == "pose + audio" for r in rows)})
    return render_template("upload.html", page="upload", rows=rows, worst=worst)


@app.route("/audio_detect")
def audio_detect_page():
    return render_template("audio_detect.html", page="audio")


AUDIO_PAGE_MODEL = C.MODELS_DIR / "audio_page_rf.joblib"
MAX_AUDIO_WINDOWS = 240   # 3 s windows every 0.5 s: the first two minutes of the file


def get_audio_page_model():
    """Random forest from train_audio_page.py, or None if it has not been trained."""
    with _lock:
        if "audio_page" not in _models:
            if AUDIO_PAGE_MODEL.exists():
                import joblib
                _models["audio_page"] = joblib.load(AUDIO_PAGE_MODEL)
            else:
                _models["audio_page"] = None
        return _models["audio_page"]


@app.route("/predict_audio", methods=["POST"])
def predict_audio():
    """Score 3 s windows every 0.5 s (as in training) and judge the file on their mean.

    The random forest from train_audio_page.py is used when present; the
    paper's audio-only LSTM is the fallback (it over-calls violence)."""
    file = request.files.get("file")
    if not file or not file.filename:
        return jsonify({"error": "No file uploaded"}), 400
    forest = get_audio_page_model()
    lstm = None if forest is not None else get_model("audio", "audio")
    if forest is None and lstm is None:
        return jsonify({"error": "Audio model not trained. Run train_audio_page.py first."}), 503
    path = save_upload(file)
    try:
        audio = load_audio(str(path))
    finally:
        path.unlink(missing_ok=True)
    if audio is None:
        return jsonify({"error": "No audio could be read from that file."}), 400
    duration = len(audio) / C.SAMPLE_RATE
    starts, seqs = [], []
    for start, end in segment_windows(duration, max_segments=MAX_AUDIO_WINDOWS, stride=C.SEGMENT_STRIDE_SECONDS):
        feats, ok = audio_sequence(audio, start, end)
        if ok:
            starts.append(start)
            seqs.append(feats)
    if not seqs:
        return jsonify({"error": "The audio is silent or too short."}), 400
    if forest is not None:
        probs = forest.predict_proba(audio_summary(np.stack(seqs)))[:, 1]
    else:
        probs = np.array([violence_probability(lstm, s) for s in seqs])
    p = float(probs.mean())
    peak = int(np.argmax(probs))
    send_alert(p, "audio upload")
    return jsonify({"verdict": "VIOLENCE DETECTED" if p >= 0.5 else "Normal",
                    "confidence": f"{p * 100:.1f}%", "is_violent": p >= 0.5, "segments": len(probs),
                    "peak": f"{probs[peak] * 100:.1f}% at {starts[peak]:.1f}-{starts[peak] + C.SEGMENT_SECONDS:.1f} s",
                    "model": "random forest on MFCC summaries" if forest is not None else "audio-only LSTM",
                    "probability": p, "duration": duration,
                    "windows": [{"start": st, "end": st + C.SEGMENT_SECONDS, "p": round(float(q), 4)}
                                for st, q in zip(starts, probs)]})


class CameraReader:
    """Reads the camera on its own thread and keeps only the newest frame.

    Reading and processing in one loop let the camera driver's queue back up
    while YOLO ran, and cap.read() then hung for good (seen after 30-90 s on
    the development laptop). Here the camera is drained continuously, the
    processing loop takes whatever frame is newest, and stalled() reports a
    camera that has stopped delivering so it can be reopened."""

    def __init__(self, camera):
        self.camera = camera
        self.cap = self._open()
        self.lock = threading.Lock()
        self.frame, self.frame_t, self.seq = None, None, 0
        self.opened_t = time.time()
        self.stop = False
        if self.cap is not None:
            threading.Thread(target=self._loop, daemon=True, name="camera-reader").start()

    def _open(self):
        # Media Foundation first (30 fps on the development laptop; DirectShow gave 16).
        backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW] if os.name == "nt" else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(self.camera, backend)
            if cap.isOpened():
                return cap
            cap.release()
        return None

    @property
    def ok(self):
        return self.cap is not None

    def _loop(self):
        while not self.stop:
            ok, f = self.cap.read()
            if ok and f is not None:
                with self.lock:
                    self.frame, self.frame_t, self.seq = f, time.time(), self.seq + 1
            else:
                time.sleep(0.01)

    def latest(self):
        with self.lock:
            return self.seq, self.frame, self.frame_t

    def stalled(self, seconds=3.0):
        last = self.frame_t or self.opened_t
        return time.time() - last > seconds

    def close(self):
        """Stop reading. A read that is stuck inside the driver may never
        return, so the release happens on a throwaway thread."""
        self.stop = True
        if self.cap is not None:
            threading.Thread(target=self.cap.release, daemon=True).start()


class LiveMonitor(threading.Thread):
    """One background worker owns the camera and microphone. Browser streams
    only read its latest frame, so a dropped connection, a page reload or a
    second tab neither stops nor restarts it. A camera that stops delivering
    frames for 3 s is reopened. The worker stops (releasing camera and
    microphone) when nobody has watched for IDLE_SECONDS."""

    IDLE_SECONDS = 15

    def __init__(self, use_audio: bool, camera=C.LIVE_CAMERA):
        super().__init__(daemon=True, name="live-monitor")
        self.use_audio, self.camera = use_audio, camera
        self.cond = threading.Condition()
        self.jpeg, self.seq = None, 0
        self.last_viewer = time.time()
        self.stop_requested = False
        self.state = {"running": True, "starting": True, "audio_enabled": use_audio, "camera_ok": False,
                      "camera_reopens": 0, "microphone": False, "microphone_error": None, "frames": 0,
                      "predictions": 0, "fps": 0.0, "label": "Starting...", "probability": None,
                      "model": None, "p_video": None, "p_multimodal": None, "audio_rms": 0.0,
                      "pose_ms": 0.0, "predict_ms": 0.0, "multimodal_share": 0.0,
                      "last_frame_age_s": None, "error": None, "stopped_by_user": False}
        self._last_frame_t = None

    # -- called from request threads
    def touch(self):
        self.last_viewer = time.time()

    def status(self):
        s = dict(self.state)
        if self._last_frame_t is not None:
            s["last_frame_age_s"] = round(time.time() - self._last_frame_t, 2)
        return s

    def frames(self):
        """MJPEG parts for one browser connection."""
        seen = -1
        while self.is_alive():
            with self.cond:
                self.cond.wait_for(lambda: self.seq != seen or not self.is_alive(), timeout=2.0)
                jpeg, seen = self.jpeg, self.seq
            self.touch()
            if jpeg is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"

    # -- the worker
    def _publish(self, img):
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.cond:
                self.jpeg, self.seq = jpg.tobytes(), self.seq + 1
                self.cond.notify_all()

    def run(self):
        st, mic, cap = self.state, None, None
        try:
            video_entry = get_model("video", "all")
            mm_entry = get_model("multimodal", "audio") if self.use_audio else None
            pose = get_pose()
            if mm_entry is not None:
                mic = MicrophoneStream(device=C.LIVE_MICROPHONE)
                if not mic.start():
                    print(f"[live] microphone unavailable, pose only: {mic.error}")
                    st["microphone_error"] = mic.error
                    mic = None
            st["microphone"] = mic is not None
            detector = LiveDetector(video_entry, mm_entry, mic, min_rms=C.LIVE_MIC_MIN_RMS) if video_entry else None
            if detector:
                detector.warmup()

            cap = CameraReader(self.camera)
            st["camera_ok"] = cap.ok
            if not cap.ok:
                st["error"] = f"camera {self.camera} could not be opened (in use by another app?)"
                return
            st["starting"], st["label"] = False, "Collecting..."
            frame_times, n_mm, pred, done_seq = [], 0, None, 0

            while not self.stop_requested and time.time() - self.last_viewer < self.IDLE_SECONDS:
                if cap.stalled():
                    print("[live] camera stopped delivering frames; reopening it")
                    cap.close()
                    time.sleep(0.5)
                    cap = CameraReader(self.camera)
                    st["camera_reopens"] += 1
                    st["camera_ok"] = cap.ok
                    if not cap.ok:
                        st["error"] = "camera lost and could not be reopened"
                        return
                    done_seq = 0
                    continue
                seq, frame, now = cap.latest()
                if frame is None or seq == done_seq:
                    time.sleep(0.003)
                    continue
                done_seq = seq
                self._last_frame_t = now
                t0 = time.perf_counter()
                result = pose.model(frame, imgsz=C.POSE_IMG_SIZE, verbose=False, device=pose.device)[0]
                frame_times = [t for t in frame_times if now - t < 2.0] + [now]
                st["frames"] += 1
                st["pose_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                st["fps"] = round((len(frame_times) - 1) / max(now - frame_times[0], 1e-6), 1) \
                    if len(frame_times) > 1 else 0.0

                if detector:
                    detector.add_keypoints(pose.keypoints_from_result(result), now)
                    new = detector.maybe_predict(now)
                    if new is not None:
                        pred = new
                        n_mm += pred.p_multimodal is not None
                        st["predictions"] += 1
                        st.update(label="Violence" if pred.probability >= 0.5 else "Normal",
                                  probability=round(pred.probability, 4), model=pred.model,
                                  p_video=round(pred.p_video, 4),
                                  p_multimodal=None if pred.p_multimodal is None else round(pred.p_multimodal, 4),
                                  audio_rms=round(pred.audio_rms, 5), predict_ms=round(pred.ms, 1),
                                  multimodal_share=round(n_mm / st["predictions"], 3))
                        send_alert(pred.probability, f"live camera ({pred.model})", frame)

                # Only the pose skeleton is drawn on the frame; the page shows the
                # verdict, scores and microphone level around it.
                shown = result.plot(boxes=False)
                if not detector:
                    cv2.putText(shown, "No model: run train.py", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                                (255, 255, 255), 2)
                self._publish(shown)
        except Exception as e:   # keep the reason visible on the page instead of a frozen image
            st["error"] = f"{type(e).__name__}: {e}"
            print(f"[live] stopped: {st['error']}")
        finally:
            if cap is not None:
                cap.close()
            if mic is not None:
                mic.close()
            st["running"] = False
            with self.cond:
                self.cond.notify_all()


_monitor_lock = threading.Lock()
_monitor: LiveMonitor | None = None


def get_monitor(use_audio: bool, start: bool = True) -> LiveMonitor | None:
    """The running monitor; a new one if none is running or the microphone
    setting changed."""
    global _monitor
    with _monitor_lock:
        m = _monitor
        if m is not None and m.is_alive() and m.use_audio != use_audio and start:
            m.stop_requested = True
            m.join(timeout=5)
            m = None
        if (m is None or not m.is_alive()) and start:
            m = LiveMonitor(use_audio)
            m.start()
            _monitor = m
        if m is not None:
            m.touch()
        return m


@app.route("/live")
def live():
    use_audio = request.args.get("audio", "1") != "0"
    return render_template("live.html", page="live", ready=get_model("video", "all") is not None,
                           multimodal=get_model("multimodal", "audio") is not None, use_audio=use_audio,
                           mic_min_rms=C.LIVE_MIC_MIN_RMS)


@app.route("/video_feed")
def video_feed():
    use_audio = request.args.get("audio", "1") != "0"
    monitor = get_monitor(use_audio)
    return Response(monitor.frames(), mimetype="multipart/x-mixed-replace; boundary=frame",
                    headers={"Cache-Control": "no-store"})


@app.route("/live_stop", methods=["POST"])
def live_stop():
    """Turn the camera and microphone off now (the Stop button)."""
    m = _monitor
    if m is not None and m.is_alive():
        m.state["stopped_by_user"] = True
        m.stop_requested = True
        m.join(timeout=5)
    return jsonify({"running": m is not None and m.is_alive()})


@app.route("/live_snapshot")
def live_snapshot():
    """The newest live frame as a JPEG (for alert thumbnails)."""
    m = _monitor
    jpeg = m.jpeg if m is not None and m.is_alive() else None
    if jpeg is None:
        return jsonify({"error": "Live monitoring is not running."}), 404
    return Response(jpeg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.route("/live_status")
def live_status():
    m = _monitor
    if m is None:
        return jsonify({"running": False, "starting": False, "label": "Not started", "frames": 0})
    return jsonify(m.status())


def warm_up():
    """Load the models and run the pose model once in the background, so the
    first upload does not wait over a minute for them."""
    try:
        get_pose()([np.zeros((480, 640, 3), dtype=np.uint8)])
        for modality, subset in (("multimodal", "audio"), ("video", "all")):
            entry = get_model(modality, subset)
            if entry is not None:
                n = entry[0].input_shape[-1]
                violence_probability(entry, np.zeros((C.TIME_STEPS, n), dtype=np.float32))
        get_audio_page_model()
        print("[app] models ready")
    except Exception as e:   # the pages still load the models on first use
        print(f"[app] warm-up skipped: {e}")


if __name__ == "__main__":
    threading.Thread(target=warm_up, daemon=True, name="warm-up").start()
    print("Open http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
