| Parameter | Value |
|---|---|
| Hardware | CPU: AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD; GPU: NVIDIA GeForce RTX 2050; RAM: 7.4 GB |
| Software | Windows-10-10.0.26200-SP0; Python 3.11.9; tensorflow 2.20.0, keras 3.15.1, ultralytics 8.4.226, torch 2.11.0+cu128, opencv-python 5.1.0.95, librosa 0.11.0, numpy 2.1.3, scikit-learn 1.9.1, flask 3.1.3 |
| Pose model | yolov8n-pose.pt (sha256 c6fa93dd1ee4...), 640 px input, 17 keypoints, normalised x/y + confidence |
| Audio | 16000 Hz mono; 40 MFCCs, n_fft 512, hop 160 (10 ms); averaged over each of the 30 windows |
| Dataset | Real Life Violence Dataset: 2000 videos, 9305 segments ({'NonViolence': 4766, 'Violence': 4539}); with audio: {'NonViolence': 782, 'Violence': 3070} |
| Data split | Stratified by video, random_state 42: 1440 train / 160 validation / 400 test videos |
| Training | Up to 50 epochs, early stopping on validation loss (patience 8); batch size 32; Adam, learning rate 0.001; class-weighted loss |
| Inference | YOLO on NVIDIA GeForce RTX 2050, LSTM on CPU; 50 test videos, one 30-step segment per held-out test video, after warm-up; time.perf_counter around each stage |
