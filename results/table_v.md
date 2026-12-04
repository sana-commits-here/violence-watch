Measured on AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD; YOLO on NVIDIA GeForce RTX 2050, LSTM on CPU; 50 test videos, one 30-step segment (mean 3.00 s of video) each.

| Processing stage | Mean (ms) | Median (ms) | 95th percentile (ms) |
|---|---|---|---|
| Pose feature extraction (30 frames) | 399.4 | 317.2 | 663.6 |
| Audio feature extraction | 94.5 | 72.5 | 224.5 |
| Classifier inference | 4.9 | 4.9 | 6.2 |
| End-to-end processing | 528.4 | 473.1 | 854.5 |
