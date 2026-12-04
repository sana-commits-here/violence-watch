# Violence Watch: real-time multimodal violence detection

Code for the paper *Real-Time Multimodal Violence Detection Using Deep Learning and Computer Vision*.
Each video segment becomes 30 time steps. At each step there are:

- **51 pose features**: YOLOv8-Pose, 17 keypoints × (x, y, confidence) (Eq. 1)
- **40 MFCCs** from the clip's own soundtrack, taken at the same moment (Eq. 2)

The two are joined into a **30 × 91** sequence (Eq. 3–4) and classified as Violence or NonViolence by the Table II LSTM.

## Setup

You need Python 3.11 (TensorFlow does not support 3.13+) and ffmpeg on `PATH`.

```powershell
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

This installs the CPU build of PyTorch, so YOLOv8-Pose runs on the CPU (about 3 s per video for feature extraction).
To use an NVIDIA GPU, replace it with a CUDA build from https://pytorch.org/get-started/locally/ and pass `--device 0` to `build_dataset.py` and `measure_latency.py`.
TensorFlow on native Windows is CPU-only, but the LSTM is small enough that this does not matter.

`yolov8n-pose.pt` is downloaded automatically on first use if it is missing.

Get the data with `python download_data.py`. It needs a Kaggle API token: Kaggle → Settings → API → create a token, then save it either as `%USERPROFILE%\.kaggle\access_token` (new-style token string) or as `%USERPROFILE%\.kaggle\kaggle.json` (legacy file). It produces this layout:

```
data/Real Life Violence Dataset/Violence/      V_1.mp4 ...
data/Real Life Violence Dataset/NonViolence/   NV_1.mp4 ...
data/RAVDESS/Actor_01 ... Actor_24/            (only for the optional baseline)
yolov8n-pose.pt
```

## Reproducing the paper's tables

| Step | Command | Produces |
|---|---|---|
| 1 | `python build_dataset.py` | `features/rlvd_segments.npz`, `features/dataset_summary.json` |
| 2 | `python train.py` | `models/*.keras`, training curves in `results/history_*.png` |
| 3 | `python ravdess_baseline.py` (optional) | RAVDESS emotion-proxy row and confusion matrix |
| 4 | `python evaluate.py` | **Table IV** `results/table_iv.md`, **Figs. 4–5** `results/confusion_*.png` |
| 5 | `python measure_latency.py` | **Table V** `results/table_v.md` |
| 6 | `python environment_report.py` | **Table III** `results/table_iii.md` |

Then `python app.py` and open http://127.0.0.1:5000.

To check that everything runs before the full extraction, add `--limit 20` to step 1 and `--epochs 3` to step 2.
On an RTX 2050 with `--device 0`, step 1 takes about 25 minutes for all 2,000 videos.
`progress.ps1` shows how far it has got.

## Results (run of 4 Dec 2026)

Table IV, held-out test videos (`results/table_iv.md`):

| Model | Test clips | Accuracy | Precision | Recall | F1 | Balanced acc. |
|---|---|---|---|---|---|---|
| Video-only (pose) | 190 | 90.00 | 90.12 | 97.99 | 93.89 | 79.48 |
| Audio-only (MFCC) | 190 | 86.84 | 88.27 | 95.97 | 91.96 | 74.82 |
| **Multimodal (pose + MFCC)** | 190 | **93.16** | **95.33** | 95.97 | **95.65** | **89.45** |
| Video-only (pose), all clips | 400 | 86.00 | 81.03 | 94.00 | 87.04 | 86.00 |
| Audio-only, RAVDESS emotion proxy (separate data) | 288 | 72.22 | 70.59 | 52.17 | 60.00 | 68.86 |

The first three rows use the same 190 clips, so they are a controlled comparison.
On those clips, fusion cuts false alarms from 16 (video-only) and 19 (audio-only) to 7.
Of the 41 NonViolence test clips, 34 are now classified correctly.

Table V, measured on 50 test videos (`results/table_v.md`):

| Stage | Mean (ms) | Median (ms) |
|---|---|---|
| Pose extraction, 30 frames (RTX 2050) | 399.4 | 317.2 |
| Audio extraction | 94.5 | 72.5 |
| Classifier (CPU) | 4.9 | 4.9 |
| End to end, per 3 s segment | 528.4 | 473.1 |

So one 3-second segment is processed in about 0.5 s, roughly 6 times faster than real time.

## Method details the paper should state

**Audio comes from the video itself.**
MFCCs are computed from the clip's own soundtrack, averaged over the 1/30-segment window centred on each sampled frame. Pose and audio therefore describe the same moment (Section 3, Eq. 3). No audio is borrowed from another dataset.

**Only clips with sound are used for the audio and multimodal comparison.**
In the Real Life Violence Dataset, 699 of 1,000 Violence clips have usable sound in the analysed segment, but only 193 of 1,000 NonViolence clips do. Filling silent clips with zeros would let a model learn "silence = NonViolence", which is right about 75% of the time without learning anything about violence. So:

- The three Table IV models (video-only, audio-only, multimodal) are trained and tested on the **same** clips: those with a soundtrack.
- That makes the comparison controlled, which Section 5.2 requires.
- The pose-only model is also trained on every clip, as a reference and for the app.
- The audio subset is about 4:1 Violence to NonViolence. Training uses class weights, and the results also report balanced accuracy.

**Split.**
Stratified by video, `random_state=42`:

- 20% of videos are the **test** set, used only by `evaluate.py`.
- 10% of the remaining videos are the **validation** set, used for early stopping.
- The rest are for training.

With 2,000 videos that is 1,440 / 160 / 400.

**Sampling.**
Fixed 3-second segments (shorter clips use their full length), one per video by default (`config.py`). There are 30 evenly spaced sample times per segment, so frame spacing is the same for every clip whatever its frame rate.

**Normalisation.**
Pose x/y are divided by the frame size. Each feature is standardised with training-set statistics, so the MFCCs (c0 is in the hundreds) don't swamp the pose values.

**Person selection.**
When several people are detected, the largest bounding box is used.

**RAVDESS baseline.**
This is an emotion-proxy task: angry, fearful and surprised count as "Violence". It runs on different data, so it is reported separately and is not part of the controlled comparison.

## Layout

```
vds/config.py     every parameter (Table III reads these)
vds/features.py   aligned pose + MFCC extraction for one segment
vds/dataset.py    feature loading, split, normalisation
vds/models.py     Table II LSTM; RAVDESS 1D CNN
vds/metrics.py    accuracy, precision, recall, F1, confusion matrix
build_dataset.py, train.py, evaluate.py, measure_latency.py,
environment_report.py, ravdess_baseline.py, app.py
```

The system flags footage for a person to review. It does not decide that violence happened.
