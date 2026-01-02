# 04_testing/real_time_test.py

import cv2
import numpy as np
import os
import tensorflow as tf
from collections import deque

# Load scaler parameters first (these exist)
scaler_mean = np.load("models/scaler_mean.npy")
scaler_scale = np.load("models/scaler_scale.npy")


# Create scaler with loaded parameters
class CustomScaler:
    def __init__(self, mean, scale):
        self.mean_ = mean
        self.scale_ = scale

    def transform(self, X):
        return (X - self.mean_) / self.scale_


scaler = CustomScaler(scaler_mean, scaler_scale)

# Try loading model with multiple methods (handles corrupted .keras)
model_path = "models/hello_oneclass_model.keras"
model = None

print("Loading model...")
try:
    # Method 1: Direct .keras load
    model = tf.keras.models.load_model(model_path)
    print(f"✓ Loaded {model_path} directly")
except Exception as e1:
    print(f"Direct load failed: {e1}")
    try:
        # Method 2: Load with legacy h5 compatibility
        model = tf.keras.models.load_model(model_path, compile=False)
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        print(f"✓ Loaded {model_path} with legacy mode")
    except Exception as e2:
        print(f"Legacy load also failed: {e2}")
        print("Model file may be corrupted. Re-run training.")
        exit(1)

# For smoothing predictions
prediction_buffer = deque(maxlen=5)
confidence_threshold = 0.5


def detect_hands_opencv(frame):
    """Same hand detection as collection script"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    lower_skin2 = np.array([165, 20, 70], dtype=np.uint8)
    upper_skin2 = np.array([180, 255, 255], dtype=np.uint8)
    mask2 = cv2.inRange(hsv, lower_skin2, upper_skin2)

    mask = cv2.bitwise_or(mask, mask2)

    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)

        if area > 5000:
            x, y, w, h = cv2.boundingRect(largest_contour)
            M = cv2.moments(largest_contour)
            cx = int(M['m10'] / M['m00']) if M['m00'] > 0 else 0
            cy = int(M['m01'] / M['m00']) if M['m00'] > 0 else 0

            return True, mask, largest_contour, {
                'x': float(x), 'y': float(y), 'w': float(w), 'h': float(h),
                'center_x': float(cx), 'center_y': float(cy), 'area': float(area)
            }

    return False, mask, None, None


print("Myanmar Sign Language - Real-time Hello Detection")
print("================================================")
print("Show your HELLO sign (wave hand) in front of camera!")
print("Press 'q' to quit")
print()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Detect hand
    hand_detected, mask, contour, hand_features = detect_hands_opencv(frame)

    predicted_sign = "no_sign"
    confidence = 0.0

    if hand_detected and hand_features:
        # Extract 84 features (same as training) - FIXED float types
        features = [
            hand_features['x'], hand_features['y'],
            hand_features['w'], hand_features['h'],
            hand_features['center_x'], hand_features['center_y'],
            hand_features['area']
        ]
        # Pad to 84 features
        features = np.array(features + [0.0] * (84 - len(features)), dtype=np.float32)
        features = features.reshape(1, -1)

        # Scale and predict
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled, verbose=0)[0][0]
        confidence = float(prediction)

        if confidence > confidence_threshold:
            predicted_sign = "HELLO"
            prediction_buffer.append("HELLO")
        else:
            predicted_sign = "hand"

    # Draw visualization
    display_frame = frame.copy()

    if hand_detected and contour is not None:
        cv2.drawContours(display_frame, [contour], 0, (0, 255, 0), 3)

    # Display prediction
    color = (0, 255, 0) if predicted_sign == "HELLO" else (0, 165, 255)
    cv2.putText(display_frame, f"Sign: {predicted_sign}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
    cv2.putText(display_frame, f"Confidence: {confidence:.2f}", (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

    if prediction_buffer:
        hello_count = prediction_buffer.count("HELLO")
        cv2.putText(display_frame, f"Recent HELLOs: {hello_count}/5", (10, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow('Myanmar Sign Hello Detector', display_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✓ Testing complete!")
