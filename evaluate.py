"""Step 3: evaluate every trained model on the held-out test videos
(paper, Sections 4.4, 5.1-5.3).

    python evaluate.py

Writes, in results/:
    metrics.json            every number below, plus sample counts
    table_iv.md / .csv      Table IV (accuracy, precision, recall, F1)
    confusion_<model>.png   Figs. 4-5 style confusion matrices
The test videos are never used for training or early stopping.
"""
import csv
import json

from vds import config as C
from vds.dataset import Normalizer, inputs_for, load_features, load_or_create_split, model_paths, select
from vds.metrics import classification_metrics, plot_confusion
from train import CONFIGS

LABELS = {
    ("video", "audio"): "Video-only (pose)",
    ("audio", "audio"): "Audio-only (MFCC)",
    ("multimodal", "audio"): "Multimodal (pose + MFCC)",
    ("video", "all"): "Video-only (pose), all clips",
}


def main():
    import tensorflow as tf

    data = load_features()
    split = load_or_create_split(data)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    for modality, subset in CONFIGS:
        paths = model_paths(modality, subset)
        if not paths["model"].exists():
            print(f"skip {modality}/{subset}: {paths['model'].name} not trained")
            continue
        model = tf.keras.models.load_model(paths["model"])
        norm = Normalizer.load(paths["norm"])
        te = select(data, split, "test", subset)
        x = norm(inputs_for(data, modality)[te])
        y = data["label"][te]
        y_pred = model.predict(x, verbose=0).argmax(axis=1)
        m = classification_metrics(y, y_pred)
        m.update(modality=modality, subset=subset, label=LABELS[(modality, subset)])
        key = f"{modality}_{subset}"
        results[key] = m
        plot_confusion(m, LABELS[(modality, subset)], C.RESULTS_DIR / f"confusion_{key}.png")
        print(f"{LABELS[(modality, subset)]:32s} n={m['n']:4d}  acc {m['accuracy']*100:6.2f}  "
              f"P {m['precision']*100:6.2f}  R {m['recall']*100:6.2f}  F1 {m['f1']*100:6.2f}")

    ravdess = C.RESULTS_DIR / "ravdess_proxy_metrics.json"
    if ravdess.exists():
        r = json.loads(ravdess.read_text())
        r["label"] = "Audio-only (RAVDESS emotion proxy, separate data)"
        results["ravdess_proxy"] = r

    if not results:
        raise SystemExit("No trained models found. Run train.py first.")

    (C.RESULTS_DIR / "metrics.json").write_text(json.dumps(results, indent=1))
    cols = ["label", "n", "accuracy", "precision", "recall", "f1", "balanced_accuracy"]
    with open(C.RESULTS_DIR / "table_iv.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for m in results.values():
            w.writerow([m["label"], m["n"]] + [f"{m[c]*100:.2f}" for c in cols[2:]])

    lines = ["| Model | Test samples | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) |",
             "|---|---|---|---|---|---|"]
    for m in results.values():
        lines.append(f"| {m['label']} | {m['n']} | {m['accuracy']*100:.2f} | {m['precision']*100:.2f} | "
                     f"{m['recall']*100:.2f} | {m['f1']*100:.2f} |")
    controlled = [k for k in ("video_audio", "audio_audio", "multimodal_audio") if k in results]
    if controlled:
        n = results[controlled[0]]["n"]
        lines.append("")
        lines.append(f"Samples are 3 s windows taken every {C.SEGMENT_STRIDE_SECONDS} s across the held-out "
                     f"test videos. The first three rows use the same {n} windows (those with usable sound), "
                     "so they are a controlled comparison. Violence is the positive class.")
    (C.RESULTS_DIR / "table_iv.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {C.RESULTS_DIR / 'table_iv.md'}")


if __name__ == "__main__":
    main()
