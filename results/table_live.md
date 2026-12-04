Live replay of 400 held-out test videos through vds/live.py (YOLO on NVIDIA GeForce RTX 2050, prediction every 0.5 s over the last 3 s; 0 videos too short to fill a window).

**Windows that had sound** (both models on the same windows):

| Mode | Samples | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | Balanced acc. (%) |
|---|---|---|---|---|---|---|
| Pose only | 1160 | 91.72 | 92.08 | 92.95 | 92.51 | 91.59 |
| Pose + audio | 1160 | 95.52 | 96.21 | 95.61 | 95.91 | 95.51 |

**Every window** (53% had sound):

| Mode | Samples | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | Balanced acc. (%) |
|---|---|---|---|---|---|---|
| Pose only (camera only) | 2178 | 88.20 | 80.56 | 93.70 | 86.64 | 89.05 |
| Live multimodal (audio when present) | 2178 | 90.22 | 83.01 | 95.61 | 88.87 | 91.06 |

**Clip level** (mean window probability >= 0.5):

| Mode | Samples | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | Balanced acc. (%) |
|---|---|---|---|---|---|---|
| Pose only, all clips | 400 | 87.00 | 81.36 | 96.00 | 88.07 | 87.00 |
| Live multimodal, all clips | 400 | 90.25 | 85.15 | 97.50 | 90.91 | 90.25 |
| Pose only, clips with sound | 190 | 88.42 | 90.45 | 95.30 | 92.81 | 79.36 |
| Live multimodal, clips with sound | 190 | 95.26 | 96.67 | 97.32 | 96.99 | 92.56 |

**Alerts** (any window >= 85%):

| Mode | Violent clips alerted | Non-violent clips alerted (false alarms) | Median time to first alert (s) |
|---|---|---|---|
| Pose only | 155/200 | 25/200 | 2.87 |
| Live multimodal | 189/200 | 27/200 | 2.87 |

**Speed**:

- Pose per frame: mean 21.2 ms, 95th percentile 33.2 ms (up to 47 frames a second)
- Audio features + both models per prediction: median 10.1 ms, 95th percentile 16.7 ms, mean 17.5 ms (the mean includes a few one-off pauses)
