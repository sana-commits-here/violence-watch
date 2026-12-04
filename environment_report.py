"""Step 5: fill in Table III (paper, Section 4.2) from the actual run.

    python environment_report.py

Reads the config, the dataset summary, the split and the training runs, and
records the machine and library versions. Writes results/environment.json
and results/table_iii.md.
"""
import hashlib
import json
import platform
from importlib import metadata

from vds import config as C
from vds.dataset import SPLIT_FILE, model_paths
from train import CONFIGS

LIBS = ["tensorflow", "keras", "ultralytics", "torch", "opencv-python", "librosa",
        "numpy", "scikit-learn", "flask"]


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def ram_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:
        return "unknown"


def gpu():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "none (CPU only)"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    env = {
        "hardware": {"cpu": platform.processor() or platform.machine(), "gpu": gpu(), "ram_gb": ram_gb()},
        "software": {"os": platform.platform(), "python": platform.python_version(),
                     "libraries": {n: version(n) for n in LIBS}},
        "pose_model": {"checkpoint": C.POSE_CHECKPOINT.name,
                       "sha256": sha256(C.POSE_CHECKPOINT) if C.POSE_CHECKPOINT.exists() else "missing",
                       "image_size": C.POSE_IMG_SIZE, "keypoints": C.NUM_KEYPOINTS,
                       "coordinates": "normalised to [0, 1] by frame size"},
        "audio": {"sample_rate": C.SAMPLE_RATE, "n_mfcc": C.N_MFCC, "n_fft": C.N_FFT,
                  "hop_length": C.HOP_LENGTH, "decoder": "ffmpeg, mono"},
        "sampling": {"time_steps": C.TIME_STEPS, "segment_seconds": C.SEGMENT_SECONDS,
                     "max_segments_per_video": C.MAX_SEGMENTS_PER_VIDEO},
    }
    summ = C.FEATURES_DIR / "dataset_summary.json"
    if summ.exists():
        env["dataset"] = json.loads(summ.read_text())
        env["dataset"].pop("videos_failed", None)
    split_path = C.FEATURES_DIR / SPLIT_FILE
    if split_path.exists():
        s = json.loads(split_path.read_text())
        env["split"] = {"train_videos": len(s["train"]), "val_videos": len(s["val"]),
                        "test_videos": len(s["test"]), **s["params"]}
    runs = {}
    for modality, subset in CONFIGS:
        p = model_paths(modality, subset)["run"]
        if p.exists():
            r = json.loads(p.read_text())
            r.pop("history", None)
            runs[f"{modality}_{subset}"] = r
    env["training"] = runs
    lat = C.RESULTS_DIR / "latency.json"
    if lat.exists():
        l = json.loads(lat.read_text())
        env["inference"] = {"hardware": l["hardware"], "videos_timed": l["videos_timed"],
                            "procedure": "one 30-step segment per held-out test video, after warm-up; "
                                         "time.perf_counter around each stage"}

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.RESULTS_DIR / "environment.json").write_text(json.dumps(env, indent=1))

    libs = env["software"]["libraries"]
    rows = [
        ("Hardware", f"CPU: {env['hardware']['cpu']}; GPU: {env['hardware']['gpu']}; RAM: {env['hardware']['ram_gb']} GB"),
        ("Software", f"{env['software']['os']}; Python {env['software']['python']}; "
                     + ", ".join(f"{k} {v}" for k, v in libs.items() if v != "not installed")),
        ("Pose model", f"{C.POSE_CHECKPOINT.name} (sha256 {env['pose_model']['sha256'][:12]}...), "
                       f"{C.POSE_IMG_SIZE} px input, 17 keypoints, normalised x/y + confidence"),
        ("Audio", f"{C.SAMPLE_RATE} Hz mono; {C.N_MFCC} MFCCs, n_fft {C.N_FFT}, hop {C.HOP_LENGTH} "
                  f"(10 ms); averaged over each of the {C.TIME_STEPS} windows"),
    ]
    if "dataset" in env:
        d = env["dataset"]
        rows.append(("Dataset", f"Real Life Violence Dataset: {d['videos_used']} videos, {d['segments']} "
                                f"segments ({d['segments_by_class']}); with audio: {d['segments_with_audio_by_class']}"))
    if "split" in env:
        s = env["split"]
        rows.append(("Data split", f"Stratified by video, random_state {s['random_state']}: "
                                   f"{s['train_videos']} train / {s['val_videos']} validation / {s['test_videos']} test videos"))
    if runs:
        r = next(iter(runs.values()))
        rows.append(("Training", f"Up to {r['epochs_max']} epochs, early stopping on validation loss "
                                 f"(patience {r['early_stopping']['patience']}); batch size {r['batch_size']}; "
                                 f"Adam, learning rate {r['learning_rate']}; class-weighted loss"))
    if "inference" in env:
        i = env["inference"]
        rows.append(("Inference", f"YOLO on {i['hardware']['yolo_device']}, LSTM on {i['hardware']['tensorflow_device']}; "
                                  f"{i['videos_timed']} test videos, {i['procedure']}"))
    lines = ["| Parameter | Value |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows]
    (C.RESULTS_DIR / "table_iii.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
