"""Loading the extracted features, the fixed split, and normalisation.

Why audio and multimodal use only clips that have sound
-------------------------------------------------------
In the Real Life Violence Dataset, 745 of the 1,000 Violence clips have an
audio track but only 193 of the 1,000 NonViolence clips do. If silent clips
were kept with all-zero MFCCs, "is there any sound?" alone would predict the
label for about 78% of clips, and an audio or multimodal model would learn
that shortcut instead of anything about violence. So every model in the
Table IV comparison is trained and tested on the same subset: clips with
usable audio (`subset="audio"`). The video-only model is also reported on
all clips (`subset="all"`) for reference.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config as C

DATASET_FILE = "rlvd_segments.npz"
SPLIT_FILE = "split.json"


def load_features(features_dir: Path = C.FEATURES_DIR) -> dict:
    with np.load(Path(features_dir) / DATASET_FILE, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def make_split(video_ids: np.ndarray, labels: np.ndarray,
               test_size: float = C.TEST_SIZE, val_size: float = C.VAL_SIZE_OF_TRAIN,
               random_state: int = C.RANDOM_STATE) -> dict:
    """Stratified split by *video*, so segments of one video never sit on
    both sides. Returns lists of video ids for train / val / test."""
    from sklearn.model_selection import train_test_split

    vids, idx = np.unique(video_ids, return_index=True)
    vlabels = labels[idx]
    train_v, test_v = train_test_split(vids, test_size=test_size, stratify=vlabels,
                                       random_state=random_state)
    train_lab = vlabels[np.isin(vids, train_v)]
    train_v_sorted = vids[np.isin(vids, train_v)]
    fit_v, val_v = train_test_split(train_v_sorted, test_size=val_size, stratify=train_lab,
                                    random_state=random_state)
    return {"train": sorted(fit_v.tolist()), "val": sorted(val_v.tolist()),
            "test": sorted(test_v.tolist()),
            "params": {"test_size": test_size, "val_size_of_train": val_size,
                       "random_state": random_state, "grouped_by": "video",
                       "stratified": True}}


def load_or_create_split(data: dict, features_dir: Path = C.FEATURES_DIR) -> dict:
    path = Path(features_dir) / SPLIT_FILE
    if path.exists():
        return json.loads(path.read_text())
    split = make_split(data["video_id"], data["label"])
    path.write_text(json.dumps(split, indent=1))
    return split


def select(data: dict, split: dict, part: str, subset: str) -> np.ndarray:
    """Boolean mask of the samples in one split part and subset."""
    mask = np.isin(data["video_id"], split[part])
    if subset == "audio":
        mask &= data["has_audio"].astype(bool)
    elif subset != "all":
        raise ValueError(f"unknown subset {subset!r}")
    return mask


def inputs_for(data: dict, modality: str) -> np.ndarray:
    if modality == "video":
        return data["pose"]
    if modality == "audio":
        return data["audio"]
    if modality == "multimodal":
        return np.concatenate([data["pose"], data["audio"]], axis=2)
    raise ValueError(f"unknown modality {modality!r}")


class Normalizer:
    """Per-feature standardisation fitted on the training samples only.
    Pose coordinates and confidences are already in [0, 1]; MFCCs are not
    (c0 is in the hundreds), so without this the audio half of the fused
    vector would swamp the pose half."""

    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    @classmethod
    def fit(cls, x: np.ndarray) -> "Normalizer":
        flat = x.reshape(-1, x.shape[-1])
        std = flat.std(axis=0)
        std[std < 1e-6] = 1.0
        return cls(flat.mean(axis=0), std)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"mean": self.mean.tolist(), "std": self.std.tolist()}))

    @classmethod
    def load(cls, path: Path) -> "Normalizer":
        d = json.loads(Path(path).read_text())
        return cls(d["mean"], d["std"])


def model_paths(modality: str, subset: str, models_dir: Path = C.MODELS_DIR) -> dict:
    stem = f"{modality}_{subset}"
    models_dir = Path(models_dir)
    return {"model": models_dir / f"{stem}.keras",
            "norm": models_dir / f"{stem}_norm.json",
            "run": models_dir / f"{stem}_run.json"}
