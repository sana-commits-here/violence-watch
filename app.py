"""Flask interface (paper, Sections 1 and 3): upload a video and detect.

    python app.py            then open http://127.0.0.1:5000

Uses exactly the same feature extraction as training (vds.features), so a
video is processed the same way here as in the experiments.

Which model answers:
    Video upload   multimodal model for segments with a soundtrack;
                   pose-only model (trained on all clips) for silent ones
    Audio upload   audio-only model
    Live webcam    pose-only model. Live microphone fusion is future work in
                   the paper, so no audio is faked here.
An alert goes to the Discord webhook in DISCORD_WEBHOOK_URL (if set) when
the violence probability reaches config.ALERT_THRESHOLD.
"""
import collections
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
from vds.features import PoseExtractor, audio_sequence, extract_segments, load_audio, sample_times, segment_windows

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


def violence_probability(entry, x):
    model, norm = entry
    # predict_on_batch runs the compiled graph: ~4 ms vs ~200 ms for an eager model(x) call.
    return float(model.predict_on_batch(norm(x[None]))[0, C.POSITIVE_CLASS])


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


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "GET":
        return render_template("upload.html")
    file = request.files.get("file")
    if not file or not file.filename:
        return render_template("upload.html", error="Choose a video file first.")
    path = save_upload(file)
    try:
        segments = extract_segments(str(path), get_pose(), max_segments=MAX_UPLOAD_SEGMENTS)
    except Exception as e:
        return render_template("upload.html", error=f"Could not read the video: {e}")
    finally:
        path.unlink(missing_ok=True)
    if not segments:
        return render_template("upload.html", error="The video has no readable frames.")

    multimodal, video_only = get_model("multimodal", "audio"), get_model("video", "all")
    rows = []
    for s in segments:
        if s.has_audio and multimodal:
            p, used = violence_probability(multimodal, s.fused), "Multimodal (pose + audio)"
        elif video_only:
            p, used = violence_probability(video_only, s.pose), "Video-only (pose)"
        else:
            return render_template("upload.html", error="No trained model found. Run train.py first.")
        rows.append({"start": s.start, "end": s.end, "prob": round(p * 100, 1), "model": used,
                     "violent": p >= 0.5})
    worst = max(rows, key=lambda r: r["prob"])
    send_alert(worst["prob"] / 100, f"uploaded video, {worst['start']:.0f}-{worst['end']:.0f} s")
    return render_template("upload.html", rows=rows, worst=worst)


@app.route("/audio_detect")
def audio_detect_page():
    return render_template("audio_detect.html")


@app.route("/predict_audio", methods=["POST"])
def predict_audio():
    file = request.files.get("file")
    if not file or not file.filename:
        return jsonify({"error": "No file uploaded"}), 400
    entry = get_model("audio", "audio")
    if entry is None:
        return jsonify({"error": "Audio model not trained. Run train.py first."}), 503
    path = save_upload(file)
    try:
        audio = load_audio(str(path))
    finally:
        path.unlink(missing_ok=True)
    if audio is None:
        return jsonify({"error": "No audio could be read from that file."}), 400
    duration = len(audio) / C.SAMPLE_RATE
    probs = []
    for start, end in segment_windows(duration, max_segments=MAX_UPLOAD_SEGMENTS):
        feats, ok = audio_sequence(audio, start, end)
        if ok:
            probs.append(violence_probability(entry, feats))
    if not probs:
        return jsonify({"error": "The audio is silent or too short."}), 400
    p = max(probs)
    send_alert(p, "audio upload")
    return jsonify({"verdict": "VIOLENCE DETECTED" if p >= 0.5 else "Normal",
                    "confidence": f"{p * 100:.1f}%", "is_violent": p >= 0.5, "segments": len(probs)})


@app.route("/live")
def live():
    return render_template("live.html", ready=get_model("video", "all") is not None)


@app.route("/video_feed")
def video_feed():
    return Response(live_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


def live_frames(camera=0, predict_every=0.5):
    """Keeps the last SEGMENT_SECONDS of keypoints with their timestamps and,
    every `predict_every` seconds, picks the frames nearest the same 30 sample
    times used in training, so the model sees the same frame spacing."""
    entry = get_model("video", "all")
    pose = get_pose()
    cap = cv2.VideoCapture(camera)
    history = collections.deque()
    label, prob, last_pred = "Collecting...", 0.0, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.time()
            result = pose.model(frame, imgsz=C.POSE_IMG_SIZE, verbose=False, device=pose.device)[0]
            history.append((now, pose.keypoints_from_result(result)))
            while history and now - history[0][0] > C.SEGMENT_SECONDS:
                history.popleft()
            span = now - history[0][0]
            if entry and span >= C.SEGMENT_SECONDS * 0.95 and now - last_pred >= predict_every:
                ts = np.array([t for t, _ in history])
                kps = np.stack([k for _, k in history])
                want = sample_times(ts[0], ts[0] + span)
                seq = kps[[int(np.argmin(np.abs(ts - t))) for t in want]]
                prob = violence_probability(entry, seq)
                label = "Violence" if prob >= 0.5 else "Normal"
                last_pred = now
                send_alert(prob, "live camera", frame)
            shown = result.plot()
            if not entry:
                label = "No model: run train.py"
            colour = (0, 0, 255) if label == "Violence" else (40, 160, 40)
            cv2.rectangle(shown, (0, 0), (shown.shape[1], 44), colour, -1)
            cv2.putText(shown, f"{label}  {prob * 100:.0f}%", (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 2)
            ok, jpg = cv2.imencode(".jpg", shown)
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
    finally:
        cap.release()


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
