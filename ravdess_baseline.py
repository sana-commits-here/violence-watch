"""Optional: the RAVDESS emotion-proxy audio baseline (paper, Table IV
"Audio-only" and Fig. 5).

    python ravdess_baseline.py --ravdess data/RAVDESS

RAVDESS contains acted emotional speech, not violent events. Emotions in
config.RAVDESS_PROXY_EMOTIONS (angry, fearful, surprised by default) are
treated as the "Violence" class. This is a proxy, measured on different
data from the RLVD models, so it is reported separately and must not be
compared with them as if it were the same task.

Split: stratified 80:20 test, random_state 42; 10% of the training part is
held back for early stopping. MFCCs: 40 coefficients, padded or cut to 174
frames. Writes results/ravdess_proxy_metrics.json and
results/confusion_ravdess_proxy.png.
"""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np

from vds import config as C
from vds.metrics import classification_metrics, plot_confusion, plot_history
from vds.models import build_audio_proxy_cnn


def mfcc_fixed(path: Path) -> np.ndarray:
    y, sr = librosa.load(path, sr=C.SAMPLE_RATE)
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=C.N_MFCC, n_fft=C.N_FFT, hop_length=C.HOP_LENGTH)
    m = m[:, :C.RAVDESS_MAX_FRAMES]
    m = np.pad(m, ((0, 0), (0, C.RAVDESS_MAX_FRAMES - m.shape[1])))
    return m.T.astype(np.float32)   # (174, 40)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ravdess", type=Path, default=C.RAVDESS_DIR)
    ap.add_argument("--emotions", nargs="+", default=C.RAVDESS_PROXY_EMOTIONS)
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    args = ap.parse_args()

    import tensorflow as tf
    from sklearn.model_selection import train_test_split
    tf.keras.utils.set_random_seed(C.RANDOM_STATE)

    files = sorted(p for p in args.ravdess.rglob("*.wav") if len(p.stem.split("-")) == 7)
    if not files:
        raise SystemExit(f"No RAVDESS .wav files under {args.ravdess}")
    # One copy per file name, in case the folder holds the dataset twice.
    seen, unique = set(), []
    for p in files:
        if p.name not in seen:
            seen.add(p.name)
            unique.append(p)
    y = np.array([int(p.stem.split("-")[2] in args.emotions) for p in unique])
    print(f"{len(unique)} clips; proxy-Violence {y.sum()}, NonViolence {(y == 0).sum()}")
    x = np.stack([mfcc_fixed(p) for p in unique])

    idx = np.arange(len(y))
    tr_i, te_i = train_test_split(idx, test_size=C.TEST_SIZE, stratify=y, random_state=C.RANDOM_STATE)
    fit_i, va_i = train_test_split(tr_i, test_size=C.VAL_SIZE_OF_TRAIN, stratify=y[tr_i],
                                   random_state=C.RANDOM_STATE)
    mean = x[fit_i].reshape(-1, C.N_MFCC).mean(0)
    std = x[fit_i].reshape(-1, C.N_MFCC).std(0) + 1e-6
    xn = (x - mean) / std
    oh = lambda v: tf.keras.utils.to_categorical(v, 2)

    model = build_audio_proxy_cnn()
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=C.EARLY_STOPPING_PATIENCE,
                                            restore_best_weights=True)
    hist = model.fit(xn[fit_i], oh(y[fit_i]), validation_data=(xn[va_i], oh(y[va_i])),
                     epochs=args.epochs, batch_size=C.BATCH_SIZE, callbacks=[stop], verbose=2)

    pred = model.predict(xn[te_i], verbose=0).argmax(1)
    m = classification_metrics(y[te_i], pred)
    m.update(modality="audio", subset="ravdess", emotions=args.emotions,
             train_samples=len(fit_i), val_samples=len(va_i), test_samples=len(te_i))
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (C.RESULTS_DIR / "ravdess_proxy_metrics.json").write_text(json.dumps(m, indent=1))
    plot_confusion(m, "Audio-only (RAVDESS emotion proxy)", C.RESULTS_DIR / "confusion_ravdess_proxy.png")
    plot_history({k: [float(v) for v in vals] for k, vals in hist.history.items()},
                 "RAVDESS proxy", C.RESULTS_DIR / "history_ravdess_proxy.png")
    model.save(C.MODELS_DIR / "ravdess_proxy.keras")
    print(json.dumps({k: m[k] for k in ("n", "accuracy", "precision", "recall", "f1")}, indent=1))


if __name__ == "__main__":
    main()
