"""Copy held-out test clips into test_samples/ for trying the app by hand.

Only videos from the test split (features/split.json) are used, so none of them
was seen in training. For each clip it copies the video and writes its own
soundtrack as a 16 kHz mono WAV (what the models use).

usage: python make_test_samples.py [--per-class 10] [--seed 0]
"""
import argparse
import csv
import json
import random
import shutil
import subprocess
from collections import defaultdict

import numpy as np

from vds import config as C

OUT = C.ROOT / "test_samples"


def clip_results():
    """Per-clip results of the live replay (results/live_windows.csv), if present."""
    path = C.ROOT / "results" / "live_windows.csv"
    rows = defaultdict(list)
    if path.exists():
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                rows[r["video"]].append(r)
    out = {}
    for video, rs in rows.items():
        rms = [float(r["audio_rms"] or 0) for r in rs]
        pv = [float(r["p_video"]) for r in rs if r["p_video"]]
        pm = [float(r["p_multimodal"]) for r in rs if r["p_multimodal"]]
        out[video] = {
            "has_sound": max(rms, default=0) >= C.SILENCE_RMS,
            "pose_only_mean": np.mean(pv) if pv else None,
            "multimodal_mean": np.mean(pm) if pm else None,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    test = json.load(open(C.ROOT / "features" / "split.json"))["test"]
    results = clip_results()
    rng = random.Random(args.seed)

    chosen = []
    for cls in ("Violence", "NonViolence"):
        clips = sorted(v for v in test if v.startswith(cls + "/"))
        # Prefer clips with a soundtrack so the audio files are worth testing.
        with_sound = [v for v in clips if results.get(v, {}).get("has_sound")]
        pool = with_sound if len(with_sound) >= args.per_class else clips
        chosen += rng.sample(pool, args.per_class)

    if OUT.exists():
        shutil.rmtree(OUT)
    manifest = []
    for video in chosen:
        cls, name = video.split("/")
        src = C.RLVD_DIR / cls / name
        vdst = OUT / "videos" / cls / name
        adst = OUT / "audio" / cls / (src.stem + ".wav")
        vdst.parent.mkdir(parents=True, exist_ok=True)
        adst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, vdst)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vn", "-ac", "1",
                        "-ar", str(C.SAMPLE_RATE), str(adst)], check=True)
        r = results.get(video, {})
        fmt = lambda p: "" if p is None else f"{p * 100:.1f}"  # noqa: E731
        manifest.append({"label": cls, "video": f"videos/{cls}/{name}", "audio": f"audio/{cls}/{adst.name}",
                         "has_sound": r.get("has_sound", ""),
                         "live_pose_only_%": fmt(r.get("pose_only_mean")),
                         "live_multimodal_%": fmt(r.get("multimodal_mean"))})
        print("copied", video)

    with open(OUT / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    print(f"{len(manifest)} clips in {OUT}")


if __name__ == "__main__":
    main()
