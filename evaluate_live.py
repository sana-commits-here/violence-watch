"""Evaluate live monitoring by replaying the held-out test videos through
the live code path (vds/live.py), frame by frame.

    python evaluate_live.py --device 0
    python evaluate_live.py --device 0 --fps 15     # a slower camera loop

Each test video stands in for a camera: its frames arrive in order with
timestamps i / fps, every frame goes through YOLOv8-Pose, and the
LiveDetector predicts every 0.5 s over the last 3 s, exactly as in the app.
The video's own soundtrack stands in for the microphone (FileAudio), so
pose and sound are synchronised the way they are live.

Unlike evaluate.py, which scores one fixed 3 s segment per video, this
scores every sliding window of the whole clip, so it shows what the live
screen would say over time.

Reported (results/live_replay.json, results/table_live.md):
  * window level: every prediction the live screen would show
  * clip level:   a clip is called Violence when its mean window probability
                  is >= 0.5
  * alerts:       share of clips with at least one window >= ALERT_THRESHOLD,
                  and how soon the first one came
  * speed:        pose time per frame and audio + model time per prediction
Videos shorter than about 3 s never fill a window and are counted apart.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from vds import config as C
from vds.dataset import Normalizer, load_features, load_or_create_split, model_paths
from vds.features import PoseExtractor, load_audio, video_info
from vds.live import FileAudio, LiveDetector
from vds.metrics import classification_metrics, plot_confusion


def load_entry(modality, subset):
    import tensorflow as tf
    p = model_paths(modality, subset)
    return tf.keras.models.load_model(p["model"]), Normalizer.load(p["norm"])


def stats(v):
    v = np.asarray(v, dtype=float)
    return {"mean": float(v.mean()), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)),
            "n": int(v.size)} if v.size else {"mean": None, "median": None, "p95": None, "n": 0}


def replay(path, label, vid, pose, video_entry, mm_entry, target_fps):
    fps, _, duration = video_info(path)
    keep_every = max(1, int(round(fps / target_fps))) if target_fps else 1
    det = LiveDetector(video_entry, mm_entry, FileAudio(load_audio(path)), min_rms=C.SILENCE_RMS)
    if vid == "warmup":
        det.warmup()
    cap = cv2.VideoCapture(path)
    rows, pose_ms, i = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % keep_every == 0:
            t = i / fps
            t0 = time.perf_counter()
            kp = pose([frame])[0]
            pose_ms.append((time.perf_counter() - t0) * 1000)
            det.add_keypoints(kp, t)
            pred = det.maybe_predict(t)
            if pred is not None:
                rows.append({"video": vid, "label": label, "t": round(pred.t, 3),
                             "p_video": pred.p_video, "p_multimodal": pred.p_multimodal,
                             "audio_rms": pred.audio_rms, "predict_ms": pred.ms})
        i += 1
    cap.release()
    return rows, pose_ms, duration


def table_row(name, m):
    return (f"| {name} | {m['n']} | {m['accuracy']*100:.2f} | {m['precision']*100:.2f} | "
            f"{m['recall']*100:.2f} | {m['f1']*100:.2f} | {m['balanced_accuracy']*100:.2f} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rlvd", type=Path, default=C.RLVD_DIR)
    ap.add_argument("--device", default=None, help="YOLO device, e.g. cpu or 0")
    ap.add_argument("--fps", type=float, default=None, help="process at most this many frames a second")
    ap.add_argument("--limit", type=int, default=None, help="only the first N test videos (quick check)")
    ap.add_argument("--reuse", action="store_true",
                    help="recompute the tables from results/live_windows.csv without replaying "
                         "(speed figures are kept from the last results/live_replay.json)")
    args = ap.parse_args()

    data = load_features()
    split = load_or_create_split(data)
    label_of = dict(zip(data["video_id"].tolist(), data["label"].tolist()))
    # "Clip with sound" = its first window has usable sound, the definition used by train.py's subset.
    first_seg = data["seg_start"] == 0
    sound_of = dict(zip(data["video_id"][first_seg].tolist(), data["has_audio"][first_seg].tolist()))
    videos = split["test"][: args.limit] if args.limit else split["test"]

    if args.reuse:
        with open(C.RESULTS_DIR / "live_windows.csv", newline="") as f:
            rows = [{"video": r["video"], "label": int(r["label"]), "t": float(r["t"]),
                     "p_video": float(r["p_video"]),
                     "p_multimodal": float(r["p_multimodal"]) if r["p_multimodal"] else None,
                     "audio_rms": float(r["audio_rms"]), "predict_ms": float(r["predict_ms"])}
                    for r in csv.DictReader(f)]
        prev = json.loads((C.RESULTS_DIR / "live_replay.json").read_text())
        pose_ms, no_window = None, prev["settings"]["videos_without_window"]
        prev_speed = prev["speed"]
    else:
        video_entry = load_entry("video", "all")
        mm_entry = load_entry("multimodal", "audio")
        pose = PoseExtractor(device=args.device)
        # Warm up YOLO and both models so the first video's timings are fair.
        replay(str(args.rlvd / videos[0]), 0, "warmup", pose, video_entry, mm_entry, args.fps)

        rows, pose_ms, no_window = [], [], []
        started = time.time()
        for n, vid in enumerate(videos, 1):
            r, pm, duration = replay(str(args.rlvd / vid), label_of[vid], vid, pose, video_entry, mm_entry, args.fps)
            rows += r
            pose_ms += pm
            if not r:
                no_window.append({"video": vid, "seconds": round(duration, 2)})
            if n % 25 == 0 or n == len(videos):
                print(f"  {n}/{len(videos)} videos, {len(rows)} windows ({time.time() - started:.0f} s)")

        C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(C.RESULTS_DIR / "live_windows.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    y = np.array([r["label"] for r in rows])
    pv = np.array([r["p_video"] for r in rows])
    pm = np.array([np.nan if r["p_multimodal"] is None else r["p_multimodal"] for r in rows])
    has_mm = ~np.isnan(pm)
    p_live = np.where(has_mm, pm, pv)                      # what the live screen shows
    pred = lambda p: (p >= 0.5).astype(int)

    out = {"settings": {"fps_cap": args.fps, "predict_every_s": C.LIVE_PREDICT_EVERY,
                        "window_s": C.SEGMENT_SECONDS, "alert_threshold": C.ALERT_THRESHOLD,
                        "test_videos": len(videos), "videos_without_window": no_window}}

    # 1. Window level, controlled: windows that had sound, both models on the same windows.
    out["windows_with_sound"] = {
        "pose_only": classification_metrics(y[has_mm], pred(pv[has_mm])),
        "pose_plus_audio": classification_metrics(y[has_mm], pred(pm[has_mm])),
    }
    # 2. Window level, every window of every clip: live system vs camera-only.
    out["all_windows"] = {
        "pose_only": classification_metrics(y, pred(pv)),
        "live_multimodal": classification_metrics(y, pred(p_live)),
        "share_with_audio": float(has_mm.mean()),
    }
    # 3. Clip level: mean window probability.
    clips = sorted({r["video"] for r in rows})
    idx = {v: np.array([i for i, r in enumerate(rows) if r["video"] == v]) for v in clips}
    yc = np.array([label_of[v] for v in clips])
    pc_video = np.array([pv[idx[v]].mean() for v in clips])
    pc_live = np.array([p_live[idx[v]].mean() for v in clips])
    sound_clip = np.array([bool(sound_of[v]) for v in clips])
    out["clips"] = {
        "pose_only": classification_metrics(yc, pred(pc_video)),
        "live_multimodal": classification_metrics(yc, pred(pc_live)),
        "sound_clips_pose_only": classification_metrics(yc[sound_clip], pred(pc_video[sound_clip])),
        "sound_clips_live_multimodal": classification_metrics(yc[sound_clip], pred(pc_live[sound_clip])),
    }
    # 4. Alerts: any window at or above the alert threshold.
    def alerts(p):
        res = {}
        for lab, name in [(1, "Violence"), (0, "NonViolence")]:
            cl = [v for v in clips if label_of[v] == lab]
            fired = [v for v in cl if (p[idx[v]] >= C.ALERT_THRESHOLD).any()]
            first = [float(np.array([rows[i]["t"] for i in idx[v]])[p[idx[v]] >= C.ALERT_THRESHOLD][0])
                     for v in fired]
            res[name] = {"clips": len(cl), "clips_alerted": len(fired),
                         "share": len(fired) / len(cl) if cl else None,
                         "first_alert_s": stats(first)}
        return res
    out["alerts"] = {"pose_only": alerts(pv), "live_multimodal": alerts(p_live)}
    # 5. Speed.
    if pose_ms is None:      # --reuse
        out["speed"] = prev_speed
    else:
        pred_ms = [r["predict_ms"] for r in rows]
        out["speed"] = {"pose_ms_per_frame": stats(pose_ms), "predict_ms": stats(pred_ms),
                        "max_fps_pose": 1000 / float(np.mean(pose_ms))}
        import torch
        out["speed"]["yolo_device"] = (torch.cuda.get_device_name(0)
                                       if torch.cuda.is_available() and args.device != "cpu" else "CPU")
    (C.RESULTS_DIR / "live_replay.json").write_text(json.dumps(out, indent=1))
    plot_confusion(out["clips"]["live_multimodal"], "Live multimodal (clip level)",
                   C.RESULTS_DIR / "confusion_live_multimodal.png")

    hdr = ["| Mode | Samples | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | Balanced acc. (%) |",
           "|---|---|---|---|---|---|---|"]
    s = out["speed"]
    a_pose, a_live = out["alerts"]["pose_only"], out["alerts"]["live_multimodal"]
    lines = [f"Live replay of {len(videos)} held-out test videos through vds/live.py "
             f"(YOLO on {s['yolo_device']}, prediction every {C.LIVE_PREDICT_EVERY} s over the last "
             f"{C.SEGMENT_SECONDS:.0f} s; {len(no_window)} videos too short to fill a window).", "",
             "**Windows that had sound** (both models on the same windows):", ""] + hdr + [
             table_row("Pose only", out["windows_with_sound"]["pose_only"]),
             table_row("Pose + audio", out["windows_with_sound"]["pose_plus_audio"]), "",
             f"**Every window** ({out['all_windows']['share_with_audio']*100:.0f}% had sound):", ""] + hdr + [
             table_row("Pose only (camera only)", out["all_windows"]["pose_only"]),
             table_row("Live multimodal (audio when present)", out["all_windows"]["live_multimodal"]), "",
             "**Clip level** (mean window probability >= 0.5):", ""] + hdr + [
             table_row("Pose only, all clips", out["clips"]["pose_only"]),
             table_row("Live multimodal, all clips", out["clips"]["live_multimodal"]),
             table_row("Pose only, clips with sound", out["clips"]["sound_clips_pose_only"]),
             table_row("Live multimodal, clips with sound", out["clips"]["sound_clips_live_multimodal"]), "",
             f"**Alerts** (any window >= {C.ALERT_THRESHOLD:.0%}):", "",
             "| Mode | Violent clips alerted | Non-violent clips alerted (false alarms) | Median time to first alert (s) |",
             "|---|---|---|---|",
             f"| Pose only | {a_pose['Violence']['clips_alerted']}/{a_pose['Violence']['clips']} | "
             f"{a_pose['NonViolence']['clips_alerted']}/{a_pose['NonViolence']['clips']} | "
             f"{a_pose['Violence']['first_alert_s']['median']} |",
             f"| Live multimodal | {a_live['Violence']['clips_alerted']}/{a_live['Violence']['clips']} | "
             f"{a_live['NonViolence']['clips_alerted']}/{a_live['NonViolence']['clips']} | "
             f"{a_live['Violence']['first_alert_s']['median']} |", "",
             "**Speed**:", "",
             f"- Pose per frame: mean {s['pose_ms_per_frame']['mean']:.1f} ms, "
             f"95th percentile {s['pose_ms_per_frame']['p95']:.1f} ms "
             f"(up to {s['max_fps_pose']:.0f} frames a second)",
             f"- Audio features + both models per prediction: median {s['predict_ms']['median']:.1f} ms, "
             f"95th percentile {s['predict_ms']['p95']:.1f} ms, mean {s['predict_ms']['mean']:.1f} ms "
             f"(the mean includes a few one-off pauses)"]
    (C.RESULTS_DIR / "table_live.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
