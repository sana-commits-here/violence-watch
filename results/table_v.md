Measured on AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD; YOLO on NVIDIA GeForce RTX 2050, LSTM on CPU; 50 test videos, one 30-step segment (mean 3.00 s of video) each.

| Processing stage | Mean (ms) | Median (ms) | 95th percentile (ms) |
|---|---|---|---|
| Pose feature extraction (30 frames) | 367.1 | 305.4 | 591.3 |
| Audio feature extraction | 76.9 | 67.3 | 125.4 |
| Classifier inference | 3.8 | 3.6 | 5.0 |
| End-to-end processing | 467.0 | 416.2 | 738.4 |
