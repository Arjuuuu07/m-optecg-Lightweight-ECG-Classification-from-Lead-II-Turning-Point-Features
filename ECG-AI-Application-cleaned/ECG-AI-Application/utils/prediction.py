"""Model loading and prediction."""
import os
import numpy as np

# Order must match CLASSES used in training:
# ["normal_ecg_images", "abnormal_heartbeat_ecg_images", "myocardial_infarction_ecg_images"]
CLASS_NAMES = [
    "Normal ECG",
    "Abnormal Heartbeat ECG",
    "Myocardial Infarction ECG",
]

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "model", "ecg_lead2_best.keras",
)


def load_ecg_model(path: str = MODEL_PATH):
    # Imported here so the module loads fast and TF is only needed at inference
    from tensorflow.keras.models import load_model
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    return load_model(path)


def predict(model, feature_vec: np.ndarray):
    """
    feature_vec: shape (40,). Returns (probabilities[3], predicted_index).
    Model input shape is (batch, 40, 1), same as training.
    """
    x = feature_vec.reshape(1, feature_vec.shape[0], 1).astype(np.float32)
    probs = model.predict(x, verbose=0)[0]
    return probs, int(np.argmax(probs))
if __name__ == "__main__":
    print("Model path:", MODEL_PATH)
    print("Model exists:", os.path.exists(MODEL_PATH))

    model = load_ecg_model()
    model.summary()

    print("Model loaded successfully!")
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)