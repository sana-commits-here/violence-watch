| Model | Test samples | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) |
|---|---|---|---|---|---|
| Video-only (pose) | 817 | 88.13 | 89.97 | 95.25 | 92.53 |
| Audio-only (MFCC) | 817 | 84.82 | 88.01 | 93.03 | 90.45 |
| Multimodal (pose + MFCC) | 817 | 94.00 | 96.49 | 95.72 | 96.10 |
| Video-only (pose), all clips | 1848 | 86.20 | 80.55 | 93.64 | 86.60 |
| Audio-only (RAVDESS emotion proxy, separate data) | 288 | 72.22 | 70.59 | 52.17 | 60.00 |

Samples are 3 s windows taken every 0.5 s across the held-out test videos. The first three rows use the same 817 windows (those with usable sound), so they are a controlled comparison. Violence is the positive class.
