"""Step 2: train the Table IV models (paper, Section 4.3).

    python train.py                       # all four configurations below
    python train.py --modality multimodal --subset audio

Configurations:
    video      / audio   pose only,  clips with sound   (Table IV, controlled)
    audio      / audio   MFCC only,  clips with sound   (Table IV, controlled)
    multimodal / audio   pose + MFCC, clips with sound  (Table IV, controlled)
    video      / all     pose only,  every clip         (reference)

All use the Table II network, the same fixed split (features/split.json),
early stopping on the validation videos, and class weights so the
imbalance of the sound subset (about 4 Violence : 1 NonViolence) does not
push the model to always say Violence.
"""
import argparse
import json
import platform
import time

import numpy as np

from vds import config as C
from vds.dataset import (Normalizer, inputs_for, load_features, load_or_create_split,
                         model_paths, select)
from vds.metrics import plot_history
from vds.models import MODALITY_FEATURES, build_lstm

CONFIGS = [("video", "audio"), ("audio", "audio"), ("multimodal", "audio"), ("video", "all")]


def class_weights(y: np.ndarray) -> dict:
    counts = np.bincount(y, minlength=2).astype(float)
    return {i: float(len(y) / (2 * counts[i])) if counts[i] else 1.0 for i in range(2)}


def train_one(data, split, modality, subset, epochs, batch_size, seed):
    import tensorflow as tf
    tf.keras.backend.clear_session()   # fresh graph per configuration (avoids retracing warnings)
    tf.keras.utils.set_random_seed(seed)

    x_all = inputs_for(data, modality)
    y_all = data["label"]
    tr, va = select(data, split, "train", subset), select(data, split, "val", subset)
    if tr.sum() == 0 or va.sum() == 0:
        raise SystemExit(f"{modality}/{subset}: no training or validation samples")

    norm = Normalizer.fit(x_all[tr])
    x_tr, x_va = norm(x_all[tr]), norm(x_all[va])
    y_tr, y_va = y_all[tr], y_all[va]
    oh = lambda y: tf.keras.utils.to_categorical(y, len(C.CLASSES))
    cw = class_weights(y_tr)

    model = build_lstm(MODALITY_FEATURES[modality])
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=C.EARLY_STOPPING_PATIENCE,
                                            restore_best_weights=True)
    print(f"\n=== {modality} / {subset}: train {len(y_tr)}, val {len(y_va)}, class weights {cw}")
    t0 = time.time()
    hist = model.fit(x_tr, oh(y_tr), validation_data=(x_va, oh(y_va)), epochs=epochs,
                     batch_size=batch_size, class_weight=cw, callbacks=[stop], verbose=2)
    seconds = time.time() - t0
    history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}

    paths = model_paths(modality, subset)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(paths["model"])
    norm.save(paths["norm"])
    run = {
        "modality": modality, "subset": subset,
        "input_shape": [C.TIME_STEPS, MODALITY_FEATURES[modality]],
        "train_samples": int(len(y_tr)), "val_samples": int(len(y_va)),
        "train_by_class": {c: int((y_tr == i).sum()) for i, c in enumerate(C.CLASSES)},
        "val_by_class": {c: int((y_va == i).sum()) for i, c in enumerate(C.CLASSES)},
        "class_weights": cw,
        "epochs_max": epochs, "epochs_run": len(history["loss"]),
        "best_epoch": int(np.argmin(history["val_loss"]) + 1),
        "batch_size": batch_size, "learning_rate": C.LEARNING_RATE, "optimizer": "Adam",
        "loss": "categorical_crossentropy",
        "early_stopping": {"monitor": "val_loss", "patience": C.EARLY_STOPPING_PATIENCE,
                           "restore_best_weights": True},
        "seed": seed, "train_seconds": round(seconds, 1),
        "tensorflow": tf.__version__, "python": platform.python_version(),
        "history": history,
    }
    paths["run"].write_text(json.dumps(run, indent=1))
    plot_history(history, f"{modality} ({subset})", C.RESULTS_DIR / f"history_{modality}_{subset}.png")
    print(f"saved {paths['model'].name}; best epoch {run['best_epoch']} of {run['epochs_run']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modality", choices=list(MODALITY_FEATURES))
    ap.add_argument("--subset", choices=["audio", "all"], default="audio")
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--batch-size", type=int, default=C.BATCH_SIZE)
    ap.add_argument("--seed", type=int, default=C.RANDOM_STATE)
    args = ap.parse_args()

    data = load_features()
    split = load_or_create_split(data)
    configs = [(args.modality, args.subset)] if args.modality else CONFIGS
    for modality, subset in configs:
        if modality in ("audio", "multimodal") and subset == "all":
            raise SystemExit("audio and multimodal models must use --subset audio "
                             "(silent clips would let the model learn 'silence = NonViolence')")
        train_one(data, split, modality, subset, args.epochs, args.batch_size, args.seed)


if __name__ == "__main__":
    main()
