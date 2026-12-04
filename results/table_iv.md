| Model | Test samples | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) |
|---|---|---|---|---|---|
| Video-only (pose) | 190 | 90.00 | 90.12 | 97.99 | 93.89 |
| Audio-only (MFCC) | 190 | 86.84 | 88.27 | 95.97 | 91.96 |
| Multimodal (pose + MFCC) | 190 | 93.16 | 95.33 | 95.97 | 95.65 |
| Video-only (pose), all clips | 400 | 86.00 | 81.03 | 94.00 | 87.04 |
| Audio-only (RAVDESS emotion proxy, separate data) | 288 | 72.22 | 70.59 | 52.17 | 60.00 |

The first three rows use the same 190 test clips (held-out videos that have a soundtrack), so they are a controlled comparison. Violence is the positive class.
