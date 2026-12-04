Live replay of 400 held-out test videos through vds/live.py (YOLO on NVIDIA GeForce RTX 2050, prediction every 0.5 s over the last 3 s; 0 videos too short to fill a window).

**Windows that had sound** (both models on the same windows):

| Mode | Samples | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | Balanced acc. (%) |
|---|---|---|---|---|---|---|
| Pose only | 1160 | 91.38 | 91.77 | 92.63 | 92.20 | 91.24 |
| Pose + audio | 1160 | 73.19 | 68.35 | 95.45 | 79.66 | 70.72 |

**Every window** (53% had sound):

| Mode | Samples | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | Balanced acc. (%) |
|---|---|---|---|---|---|---|
| Pose only (camera only) | 2178 | 87.70 | 80.12 | 92.91 | 86.04 | 88.50 |
| Live multimodal (audio when present) | 2178 | 78.01 | 66.04 | 94.94 | 77.90 | 80.63 |

**Clip level** (mean window probability >= 0.5):

| Mode | Samples | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | Balanced acc. (%) |
|---|---|---|---|---|---|---|
| Pose only, all clips | 400 | 87.00 | 81.09 | 96.50 | 88.13 | 87.00 |
| Live multimodal, all clips | 400 | 89.25 | 83.69 | 97.50 | 90.07 | 89.25 |
| Pose only, clips with sound | 190 | 88.95 | 90.51 | 95.97 | 93.16 | 79.69 |
| Live multimodal, clips with sound | 190 | 93.68 | 94.77 | 97.32 | 96.03 | 88.90 |

**Alerts** (any window >= 85%):

| Mode | Violent clips alerted | Non-violent clips alerted (false alarms) | Median time to first alert (s) |
|---|---|---|---|
| Pose only | 86/200 | 6/200 | 2.87 |
| Live multimodal | 164/200 | 14/200 | 2.87 |

**Speed**:

- Pose per frame: mean 19.7 ms, 95th percentile 31.6 ms (up to 51 frames a second)
- Audio features + both models per prediction: mean 11.1 ms, 95th percentile 15.2 ms
