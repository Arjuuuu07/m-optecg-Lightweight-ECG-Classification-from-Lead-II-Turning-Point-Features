import cv2
import numpy as np

from utils.preprocessing import process_ecg_image
from utils.prediction import load_ecg_model, predict

# 1. Load an ECG image
image_path = "test_ecg.jpg"
img = cv2.imread(image_path)

if img is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

# 2. Preprocess the image
result, error = process_ecg_image(img)

if error:
    raise ValueError(error)

feature_vec = result["feature_vec"]

print("Feature vector shape:", feature_vec.shape)
print("Number of turning points:", result["n_turning_points"])

# 3. Load model
model = load_ecg_model()

# 4. Predict
probabilities, predicted_index = predict(model, feature_vec)

classes = [
    "Normal ECG",
    "Abnormal Heartbeat ECG",
    "Myocardial Infarction ECG"
]

print("\nPrediction:", classes[predicted_index])
print("\nProbabilities:")

for name, probability in zip(classes, probabilities):
    print(f"{name}: {probability * 100:.2f}%")