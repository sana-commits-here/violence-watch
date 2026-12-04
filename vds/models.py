"""Model definitions.

`build_lstm` is the ViolenceWatch architecture of Table II. The video-only,
audio-only and multimodal configurations of Table IV use the same network
and differ only in the input width (51, 40 or 91), so the comparison
isolates the effect of each modality.
"""
from __future__ import annotations

from . import config as C

MODALITY_FEATURES = {
    "video": C.POSE_FEATURES,       # 30 x 51
    "audio": C.N_MFCC,              # 30 x 40
    "multimodal": C.FUSED_FEATURES  # 30 x 91
}


def build_lstm(num_features: int, learning_rate: float = C.LEARNING_RATE):
    """Table II: LSTM(64) -> BN -> Dropout -> LSTM(128) -> BN -> Dense(64)
    -> Dropout -> 2-class softmax; Adam; categorical cross-entropy."""
    import tensorflow as tf
    from tensorflow.keras import layers

    model = tf.keras.Sequential([
        layers.Input(shape=(C.TIME_STEPS, num_features)),
        layers.LSTM(C.LSTM1_UNITS, return_sequences=True, activation="tanh"),
        layers.BatchNormalization(),
        layers.Dropout(C.DROPOUT_1),
        layers.LSTM(C.LSTM2_UNITS, return_sequences=False, activation="tanh"),
        layers.BatchNormalization(),
        layers.Dense(C.DENSE_UNITS, activation="relu"),
        layers.Dropout(C.DROPOUT_2),
        layers.Dense(len(C.CLASSES), activation="softmax"),
    ], name="violencewatch_lstm")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def build_audio_proxy_cnn(time_steps: int = C.RAVDESS_MAX_FRAMES,
                          num_features: int = C.N_MFCC,
                          learning_rate: float = C.LEARNING_RATE):
    """1D CNN used for the RAVDESS emotion-proxy baseline (Table IV,
    Fig. 5). Same layers as the original audio model."""
    import tensorflow as tf
    from tensorflow.keras import layers

    model = tf.keras.Sequential([
        layers.Input(shape=(time_steps, num_features)),
        layers.Conv1D(64, 3, activation="relu"),
        layers.MaxPooling1D(2),
        layers.Dropout(0.3),
        layers.Conv1D(128, 3, activation="relu"),
        layers.MaxPooling1D(2),
        layers.Dropout(0.3),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(len(C.CLASSES), activation="softmax"),
    ], name="ravdess_proxy_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model
