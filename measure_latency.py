"""Step 4: measure inference time per stage (paper, Section 5.4, Table V).

    python measure_latency.py --videos 50

For each held-out test video, one 30-step segment is processed end to end:
    pose     read the 30 sampled frames + YOLOv8-Pose on them
    audio    decode the soundtrack with ffmpeg + 30 MFCC windows
    model    normalise + one forward pass of the multimodal LSTM
    total    wall-clock time for all of the above, as one call
The first few videos are run untimed to warm up the models. Results go to
results/latency.json and results/table_v.md, with the hardware they ran on.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from vds import config as C
from vds.dataset import Normalizer, load_features, load_or_create_split, model_paths
from vds.features import PoseExtractor, extract_segments


def summary(values):
    v = np.asarray(values)
    return {"mean": float(v.mean()), "median": float(np.median(v)),
            "p95": float(np.percentile(v, 95)), "n": int(len(v))}


def hardware():
    info = {"platform": platform.platform(), "processor": platform.processor(),
            "python": platform.python_version()}
    try:
        import torch
        info["yolo_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    except Exception:
        info["yolo_device"] = "unknown"
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        info["tensorflow_device"] = gpus[0].name if gpus else "CPU"
    except Exception:
        info["tensorflow_device"] = "unknown"
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rlvd", type=Path, default=C.RLVD_DIR)
    ap.add_argument("--videos", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--device", default=None, help="YOLO device, e.g. cpu or 0")
    args = ap.parse_args()

    import tensorflow as tf
    paths = model_paths("multimodal", "audio")
    model = tf.keras.models.load_model(paths["model"])
    norm = Normalizer.load(paths["norm"])
    pose = PoseExtractor(device=args.device)

    data = load_features()
    split = load_or_create_split(data)
    with_audio = set(data["video_id"][data["has_audio"]].tolist())
    test_videos = [v for v in split["test"] if v in with_audio]
    if not test_videos:
        raise SystemExit("No test videos with audio")
    chosen = test_videos[: args.warmup + args.videos]

    rows = []
    for i, vid in enumerate(chosen):
        path = str(args.rlvd / vid)
        t0 = time.perf_counter()
        seg = extract_segments(path, pose, max_segments=1)[0]
        t1 = time.perf_counter()
        x = norm(seg.fused[None])
        model.predict_on_batch(x)   # compiled graph, as the app uses
        t2 = time.perf_counter()
        if i < args.warmup:
            continue
        rows.append({"video": vid, "segment_seconds": seg.end - seg.start,
                     "pose_ms": seg.timing_ms["pose_ms"], "audio_ms": seg.timing_ms["audio_ms"],
                     "model_ms": (t2 - t1) * 1000, "total_ms": (t2 - t0) * 1000})

    out = {
        "hardware": hardware(),
        "videos_timed": len(rows),
        "pose_ms": summary([r["pose_ms"] for r in rows]),
        "audio_ms": summary([r["audio_ms"] for r in rows]),
        "model_ms": summary([r["model_ms"] for r in rows]),
        "total_ms": summary([r["total_ms"] for r in rows]),
        "mean_segment_seconds": float(np.mean([r["segment_seconds"] for r in rows])),
        "per_video": rows,
    }
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.RESULTS_DIR / "latency.json").write_text(json.dumps(out, indent=1))

    hw = out["hardware"]
    lines = [f"Measured on {hw['processor'] or hw['platform']}; YOLO on {hw['yolo_device']}, "
             f"LSTM on {hw['tensorflow_device']}; {len(rows)} test videos, one 30-step segment "
             f"(mean {out['mean_segment_seconds']:.2f} s of video) each.", "",
             "| Processing stage | Mean (ms) | Median (ms) | 95th percentile (ms) |",
             "|---|---|---|---|"]
    for key, name in [("pose_ms", "Pose feature extraction (30 frames)"),
                      ("audio_ms", "Audio feature extraction"),
                      ("model_ms", "Classifier inference"),
                      ("total_ms", "End-to-end processing")]:
        s = out[key]
        lines.append(f"| {name} | {s['mean']:.1f} | {s['median']:.1f} | {s['p95']:.1f} |")
    (C.RESULTS_DIR / "table_v.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
