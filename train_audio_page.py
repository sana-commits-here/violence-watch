"""Train the model behind the Audio Analysis page.

The paper's audio-only LSTM (Table IV) is kept for the controlled comparison,
but on its own it is a poor sound classifier: on the test clips with sound it
calls about half of the non-violent ones violent. With only ~500 non-violent
training windows, a random forest on a summary of each window's MFCCs
(per-coefficient mean, std, min, max, mean change) generalises much better.

Candidates were compared on the validation videos only; the test videos are
used once, for the report written to results/audio_page.json.

    python train_audio_page.py
"""
import json
from collections import defaultdict

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from vds import config as C
from vds.dataset import load_features, load_or_create_split, select
from vds.features import audio_summary

MODEL_PATH = C.MODELS_DIR / "audio_page_rf.joblib"


def clip_scores(video_ids, labels, probs):
    by_clip, truth = defaultdict(list), {}
    for v, y, p in zip(video_ids, labels, probs):
        by_clip[v].append(p)
        truth[v] = int(y)
    y = np.array([truth[v] for v in by_clip])
    p = np.array([np.mean(by_clip[v]) for v in by_clip])
    return y, p


def rates(y, p, threshold=0.5):
    pred = p >= threshold
    tpr = float((pred & (y == 1)).sum() / max((y == 1).sum(), 1))
    tnr = float((~pred & (y == 0)).sum() / max((y == 0).sum(), 1))
    return {"n": int(len(y)), "accuracy": float((pred == y).mean()), "violent_caught": tpr,
            "nonviolent_right": tnr, "balanced_accuracy": (tpr + tnr) / 2}


def main():
    data = load_features()
    split = load_or_create_split(data)
    masks = {part: select(data, split, part, "audio") for part in ("train", "val", "test")}
    x = {part: audio_summary(data["audio"][m]) for part, m in masks.items()}
    y = {part: data["label"][m] for part, m in masks.items()}

    model = RandomForestClassifier(n_estimators=500, min_samples_leaf=3, class_weight="balanced",
                                   n_jobs=-1, random_state=C.RANDOM_STATE)
    model.fit(x["train"], y["train"])
    C.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    report = {}
    for part in ("val", "test"):
        p = model.predict_proba(x[part])[:, 1]
        report[part] = {"windows": rates(y[part], p),
                        "clips_mean_of_windows": rates(*clip_scores(data["video_id"][masks[part]], y[part], p))}
    out = C.ROOT / "results" / "audio_page.json"
    out.write_text(json.dumps(report, indent=1))
    for part, r in report.items():
        c = r["clips_mean_of_windows"]
        print(f"{part}: {c['n']} clips, accuracy {c['accuracy'] * 100:.1f}%, violent caught "
              f"{c['violent_caught'] * 100:.1f}%, non-violent right {c['nonviolent_right'] * 100:.1f}%")
    print("saved", MODEL_PATH)


if __name__ == "__main__":
    main()
