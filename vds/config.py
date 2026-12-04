"""Every setting the paper names, in one place.

The values here are the ones written into Table III by
``environment_report.py``, so change them here rather than in the scripts.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# --- Paths (relative to the project root unless overridden on the command line)
RLVD_DIR = ROOT / "data" / "Real Life Violence Dataset"   # holds Violence/ and NonViolence/
RAVDESS_DIR = ROOT / "data" / "RAVDESS"                   # holds Actor_01 ... Actor_24
FEATURES_DIR = ROOT / "features"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
POSE_CHECKPOINT = ROOT / "yolov8n-pose.pt"

# --- Classes. Violence is the positive class (paper, Section 5.3).
CLASSES = ["NonViolence", "Violence"]   # index 1 = Violence
POSITIVE_CLASS = 1

# --- Temporal sampling (paper, Section 3 and 4.1)
TIME_STEPS = 30              # T = 30 temporal samples per segment
SEGMENT_SECONDS = 3.0        # fixed segment length; shorter videos use their full length
MAX_SEGMENTS_PER_VIDEO = 1   # 1 segment per video -> 2,000 samples, as in Section 4.1

# --- Visual branch (paper, Eq. 1)
NUM_KEYPOINTS = 17
POSE_FEATURES = NUM_KEYPOINTS * 3          # (x, y, confidence) -> 51
POSE_IMG_SIZE = 640

# --- Audio branch (paper, Eq. 2)
SAMPLE_RATE = 16000
N_MFCC = 40
N_FFT = 512                  # 32 ms window at 16 kHz
HOP_LENGTH = 160             # 10 ms hop
SILENCE_RMS = 1e-4           # below this the clip counts as having no usable audio

FUSED_FEATURES = POSE_FEATURES + N_MFCC    # 91 (Eq. 3)

# --- Split (paper, Section 4.1): stratified 80:20, random_state 42.
# A further 10% of the training videos is held back for early stopping, so the
# 20% test partition is never seen during training (Section 5.3).
TEST_SIZE = 0.20
VAL_SIZE_OF_TRAIN = 0.10
RANDOM_STATE = 42

# --- Training (Table II and Section 4.3)
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 8
LSTM1_UNITS = 64
LSTM2_UNITS = 128
DENSE_UNITS = 64
DROPOUT_1 = 0.2
DROPOUT_2 = 0.3

# --- Alerts (paper, Section 3: "may trigger an alert based on a high level of
# prediction confidence"). The webhook comes from the DISCORD_WEBHOOK_URL
# environment variable; with none set, no alert is sent.
ALERT_THRESHOLD = 0.85
ALERT_COOLDOWN_SECONDS = 20

# --- RAVDESS emotion-proxy baseline (paper, Table IV "Audio-only", Fig. 5)
# RAVDESS filename field 3: 01 neutral, 02 calm, 03 happy, 04 sad, 05 angry,
# 06 fearful, 07 disgust, 08 surprised. The reported 77.43% used 05, 06, 08.
RAVDESS_PROXY_EMOTIONS = ["05", "06", "08"]
RAVDESS_MAX_FRAMES = 174
