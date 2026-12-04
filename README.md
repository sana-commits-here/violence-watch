# Violence Watch: real-time multimodal violence detection

Code for the paper *Real-Time Multimodal Violence Detection Using Deep Learning and Computer Vision*.
Each video segment becomes 30 time steps. At each step there are:

- **51 pose features**: YOLOv8-Pose, 17 keypoints × (x, y, confidence) (Eq. 1)
- **40 MFCCs** from the clip's own soundtrack, taken at the same moment (Eq. 2)

The two are joined into a **30 × 91** sequence (Eq. 3–4) and classified as Violence or NonViolence by the Table II LSTM.

![Home page of the web interface](docs/screenshots/home.png)

## Screenshots

The Next.js interface (see [Next.js frontend](#nextjs-frontend) for how to run it).

| | |
|---|---|
| ![Measured results and the three tools](docs/screenshots/home-tools.png) | ![Model comparison, confusion matrix and latency](docs/screenshots/results.png) |
| **Overview**: measured results and the three tools | **Results**: Table IV, error breakdown and Table V |
| ![Video analysis with a timeline coloured by score](docs/screenshots/video.png) | ![Audio analysis with a waveform coloured by score](docs/screenshots/audio.png) |
| **Video analysis**: verdict, player and per-segment timeline | **Audio analysis**: waveform coloured by score and the score distribution |

## Setup

You need Python 3.11 (TensorFlow does not support 3.13+) and ffmpeg on `PATH`.

```powershell
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

This installs the CPU build of PyTorch, so YOLOv8-Pose runs on the CPU (several seconds per video for feature extraction).
To use an NVIDIA GPU, replace it with a CUDA build (this project uses `pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu128`) and pass `--device 0` to `build_dataset.py`, `measure_latency.py` and `evaluate_live.py`.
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
| 2b | `python train_audio_page.py` | `models/audio_page_rf.joblib` for the Audio Analysis page, `results/audio_page.json` |
| 7 | `python evaluate_live.py --device 0` | Live-mode results `results/table_live.md` (replays the 400 test videos through the live code) |

Then `python app.py` and open http://127.0.0.1:5000.

To check that everything runs before the full extraction, add `--limit 20` to step 1 and `--epochs 3` to step 2.
On an RTX 2050 with `--device 0`, step 1 takes about 30 minutes for all 2,000 videos and step 7 about 21 minutes.
`progress.ps1` shows how far step 1 has got.

## Live monitoring (camera + microphone)

The **LIVE MONITORING** page uses the laptop camera and microphone (`vds/live.py`):

- Every frame goes through YOLOv8-Pose; the last 3 s of keypoints are kept with their timestamps.
- Every 0.5 s, the 30 frames nearest the training sample times are taken, and the microphone audio recorded over the *same* 3 s is turned into 30 MFCC steps with the training code.
- While the microphone hears sound (RMS ≥ `LIVE_MIC_MIN_RMS`), the pose + audio model answers; when the room is quiet, the pose-only model does.
- The page shows the verdict, both models' probabilities, which model answered, a microphone level meter, and the frame rate. `/live?audio=0` turns the microphone off.

On the development laptop (RTX 2050), live mode ran at 30 frames a second, the camera's limit, with about 20 ms of pose work per frame and about 10 ms for audio features and both models per prediction.

## Next.js frontend

`frontend/` is an interactive Next.js app that uses the Flask server as its API. The Flask pages on port 5000 still work on their own.

You need Node.js 20 or later. Start both servers, each in its own terminal:

```powershell
venv\Scripts\python app.py
```

```powershell
cd frontend; npm install; npm run dev
```

Then open http://localhost:3100. Flask loads the models in the background when it starts, which takes about 45 seconds; an analysis started before then waits for it. If Flask is not running, the top bar shows "Backend offline".

| Page | What you can do |
|---|---|
| `/` | Animated measured results, the three tools, a step-by-step explanation of the model |
| `/live` | Camera with pose overlay, live gauge, 60-second history chart (hover for values), adjustable alert threshold, beep on alert, alert log with snapshots, full screen. Keys: Space stops or starts the camera, F goes full screen. The camera stops when you leave the page. |
| `/video` | Drag in a clip; the player opens at the worst moment; a timeline coloured by score (click to seek); jump between flagged moments with Shift+← / Shift+→; per-segment table; history of this session's uploads |
| `/audio` | Waveform coloured by score, click to seek, playhead while playing, score distribution |
| `/results` | Table IV by metric, confusion matrices, Table V latency, live-mode results, read from `/api/results` |

Settings:

- `NEXT_PUBLIC_API_URL` (frontend, default `http://127.0.0.1:5000`): where the Flask server is.
- `FRONTEND_ORIGINS` (Flask, default `http://localhost:3100,http://127.0.0.1:3100`): the origins allowed to call the API.

`npm run build` then `npm start` runs a production build on the same port.

The photos in `frontend/src/assets/stock/` are from Unsplash, free to use under the [Unsplash License](https://unsplash.com/license). Photographers: j.bu, Cova Software, Mark Cruz, Phil Desforges, Darien Attridge, Amjith S and Miłosz Klinowski (also credited in the site footer).

## Results (run of 4 Dec 2026)

Samples are 3-second windows taken every 0.5 s across each video (9,305 windows from 2,000 videos), the same windows the live mode sees. The test set is 400 held-out videos.

Table IV (`results/table_iv.md`):

| Model | Test windows | Accuracy | Precision | Recall | F1 | Balanced acc. |
|---|---|---|---|---|---|---|
| Video-only (pose) | 817 | 88.13 | 89.97 | 95.25 | 92.53 | 79.61 |
| Audio-only (MFCC) | 817 | 84.82 | 88.01 | 93.03 | 90.45 | 75.01 |
| **Multimodal (pose + MFCC)** | 817 | **94.00** | **96.49** | 95.72 | **96.10** | **91.95** |
| Video-only (pose), all windows | 1,848 | 86.20 | 80.55 | 93.64 | 86.60 | 86.54 |
| Audio-only, RAVDESS emotion proxy (separate data) | 288 clips | 72.22 | 70.59 | 52.17 | 60.00 | 68.86 |

The first three rows use the same 817 windows with sound, so they are a controlled comparison.
Fusion cuts false alarms there from 67 (video-only) and 80 (audio-only) to 22.

Live mode, the 400 test videos replayed through the live code (`results/table_live.md`):

| | Pose only (camera only) | Live multimodal |
|---|---|---|
| 0.5 s updates right, windows with sound | 91.72% | **95.52%** |
| 0.5 s updates right, all windows | 88.20% | **90.22%** |
| Clips right (mean over the clip), clips with sound | 88.42% | **95.26%** |
| Clips right, all 400 clips | 87.00% | **90.25%** |
| Violent clips that raised an alert (≥ 85%) | 155 / 200 | **189 / 200** |
| Non-violent clips that raised an alert | 25 / 200 | 27 / 200 |

Table V, measured on 50 test videos (`results/table_v.md`):

| Stage | Mean (ms) | Median (ms) |
|---|---|---|
| Pose extraction, 30 frames (RTX 2050) | 367.1 | 305.4 |
| Audio extraction | 76.9 | 67.3 |
| Classifier (CPU) | 3.8 | 3.6 |
| End to end, per 3 s segment | 467.0 | 416.2 |

So one 3-second segment is processed in under 0.5 s, more than 6 times faster than real time.

**Audio Analysis page.**
The paper's audio-only LSTM is kept for Table IV, but judged per clip it called about half of the non-violent test clips with sound violent.
The page instead uses a random forest on a summary of each window's MFCCs (mean, std, min, max, mean change per coefficient), chosen on the validation videos.
It scores 3 s windows every 0.5 s and averages them. On the 190 test clips with sound:

| Audio page model | Clips right | Violent caught | Non-violent right |
|---|---|---|---|
| Audio-only LSTM (old) | 84.2% | 93.3% | 51.2% |
| **Random forest (now)** | **94.7%** | **99.3%** | **78.0%** |

Sound alone is still the weakest signal: about 1 in 5 non-violent clips with loud sound (shouting, crowds, music) is flagged.

**Why sliding windows.**
The first version trained on only the first 3 s of each video.
Offline it looked fine, but replayed live, the multimodal model was right on 92.8% of first windows and only 63.8% of later ones: it had learned cues of clip openings.
Trained on windows across the whole clip, it scores 93.1% and 96.7%.
The first version's live results are kept in `results/*_v1_first_segment.*`.

## Method details the paper should state

**Audio comes from the video itself.**
MFCCs are computed from the clip's own soundtrack, averaged over the 1/30-segment window centred on each sampled frame. Pose and audio therefore describe the same moment (Section 3, Eq. 3). No audio is borrowed from another dataset.

**Only clips with sound are used for the audio and multimodal comparison.**
In the Real Life Violence Dataset, 699 of 1,000 Violence clips have usable sound in their first 3 s, but only 193 of 1,000 NonViolence clips do. Filling silent clips with zeros would let a model learn "silence = NonViolence", which is right about 75% of the time without learning anything about violence. So:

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
Fixed 3-second segments starting every 0.5 s across the clip, at most 20 per video (shorter clips use their full length; `config.py`). There are 30 evenly spaced sample times per segment, so frame spacing is the same for every clip whatever its frame rate. Overlapping segments share sample times, so each frame is run through YOLOv8-Pose only once. A window counts as having sound when its RMS is at least `SILENCE_RMS`.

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
train_audio_page.py  model for the Audio Analysis page
vds/live.py       live detector: sliding window, microphone ring buffer, fusion
download_data.py, build_dataset.py, train.py, evaluate.py, measure_latency.py,
environment_report.py, ravdess_baseline.py, evaluate_live.py, make_test_samples.py, app.py, progress.ps1
test_samples/      20 held-out test clips (video + WAV) for trying the app by hand
frontend/          Next.js interface (pages in src/app, shared parts in src/components)
```

The system flags footage for a person to review. It does not decide that violence happened.
