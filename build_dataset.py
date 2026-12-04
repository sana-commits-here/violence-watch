"""Step 1: extract aligned pose + MFCC features from the Real Life Violence
Dataset (paper, Section 4.1).

    python build_dataset.py
    python build_dataset.py --rlvd "D:/data/Real Life Violence Dataset" --limit 20

Each video is cut into fixed-length segments (config.SEGMENT_SECONDS, at most
config.MAX_SEGMENTS_PER_VIDEO per video) and 30 time steps are sampled in
each. Per-video results are cached in features/cache/, so an interrupted run
picks up where it stopped. The assembled dataset is features/rlvd_segments.npz.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from vds import config as C
from vds.dataset import DATASET_FILE
from vds.features import PoseExtractor, extract_segments

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


def list_videos(root: Path, limit: int | None):
    items = []
    for label, cls in enumerate(C.CLASSES):
        folder = root / cls
        if not folder.is_dir():
            sys.exit(f"Missing folder: {folder}")
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXT)
        if limit:
            files = files[:limit]
        items += [(p, label, f"{cls}/{p.name}") for p in files]
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rlvd", type=Path, default=C.RLVD_DIR, help="folder holding Violence/ and NonViolence/")
    ap.add_argument("--out", type=Path, default=C.FEATURES_DIR)
    ap.add_argument("--checkpoint", default=str(C.POSE_CHECKPOINT), help="YOLOv8-Pose weights")
    ap.add_argument("--limit", type=int, default=None, help="only the first N videos per class (smoke test)")
    ap.add_argument("--device", default=None, help="e.g. cpu, 0 (first GPU)")
    args = ap.parse_args()

    cache = args.out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    videos = list_videos(args.rlvd, args.limit)
    pose = PoseExtractor(args.checkpoint, device=args.device)
    print(f"{len(videos)} videos, YOLO checkpoint {args.checkpoint}")

    failed = []
    t_start = time.time()
    for n, (path, label, vid) in enumerate(videos, 1):
        cfile = cache / (vid.replace("/", "__") + ".npz")
        if cfile.exists():
            continue
        try:
            segs = extract_segments(str(path), pose)
            if not segs:
                raise IOError("video has no readable duration")
        except Exception as e:  # keep going; report at the end
            failed.append({"video": vid, "error": str(e)})
            print(f"  [skip] {vid}: {e}")
            continue
        np.savez(cfile,
                 pose=np.stack([s.pose for s in segs]),
                 audio=np.stack([s.audio for s in segs]),
                 has_audio=np.array([s.has_audio for s in segs]),
                 start=np.array([s.start for s in segs]),
                 end=np.array([s.end for s in segs]),
                 label=np.int64(label))
        if n % 25 == 0 or n == len(videos):
            rate = (time.time() - t_start) / n
            print(f"  {n}/{len(videos)}  ({rate:.1f}s/video)")

    # Assemble every cached video that belongs to this run.
    pose_l, audio_l, has_l, lab_l, vid_l, st_l, en_l = [], [], [], [], [], [], []
    for path, label, vid in videos:
        cfile = cache / (vid.replace("/", "__") + ".npz")
        if not cfile.exists():
            continue
        with np.load(cfile) as d:
            k = len(d["pose"])
            pose_l.append(d["pose"]); audio_l.append(d["audio"]); has_l.append(d["has_audio"])
            st_l.append(d["start"]); en_l.append(d["end"])
            lab_l += [label] * k
            vid_l += [vid] * k

    data = dict(pose=np.concatenate(pose_l).astype(np.float32),
                audio=np.concatenate(audio_l).astype(np.float32),
                has_audio=np.concatenate(has_l).astype(bool),
                label=np.array(lab_l, dtype=np.int64),
                video_id=np.array(vid_l),
                seg_start=np.concatenate(st_l), seg_end=np.concatenate(en_l))
    np.savez_compressed(args.out / DATASET_FILE, **data)

    lab, has = data["label"], data["has_audio"]
    summary = {
        "videos_found": len(videos),
        "videos_used": int(len(np.unique(data["video_id"]))),
        "videos_failed": failed,
        "segments": int(len(lab)),
        "segments_by_class": {c: int((lab == i).sum()) for i, c in enumerate(C.CLASSES)},
        "segments_with_audio_by_class": {c: int(((lab == i) & has).sum()) for i, c in enumerate(C.CLASSES)},
        "segment_seconds": C.SEGMENT_SECONDS, "max_segments_per_video": C.MAX_SEGMENTS_PER_VIDEO,
        "time_steps": C.TIME_STEPS, "pose_checkpoint": args.checkpoint,
    }
    (args.out / "dataset_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "videos_failed"}, indent=1))
    if failed:
        print(f"{len(failed)} videos failed; see {args.out / 'dataset_summary.json'}")


if __name__ == "__main__":
    main()
