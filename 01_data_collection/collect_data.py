import cv2
import os
import json
from datetime import datetime
import numpy as np

# Create dataset folder
os.makedirs('datasets/raw_videos', exist_ok=True)


def detect_hands_opencv(frame):
    """
    Simple hand detection using skin color detection.
    Returns True if hand-like region detected.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Skin color range in HSV
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    # Also check second skin tone range
    lower_skin2 = np.array([165, 20, 70], dtype=np.uint8)
    upper_skin2 = np.array([180, 255, 255], dtype=np.uint8)
    mask2 = cv2.inRange(hsv, lower_skin2, upper_skin2)

    mask = cv2.bitwise_or(mask, mask2)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # Find largest contour (likely the hand)
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)

        if area > 5000:  # Minimum hand size
            return True, mask, largest_contour

    return False, mask, None


def collect_sign_data(sign_name, num_videos=20):
    """Collect video samples for a specific sign."""

    print(f"\n{'=' * 50}")
    print(f"Collecting data for sign: {sign_name}")
    print(f"You will record {num_videos} videos")
    print(f"{'=' * 50}")

    collected = 0
    cap = cv2.VideoCapture(0)

    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    while collected < num_videos:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # Detect hand
        hand_detected, mask, contour = detect_hands_opencv(frame)

        # Draw detection visualization
        display_frame = frame.copy()

        if hand_detected and contour is not None:
            cv2.drawContours(display_frame, [contour], 0, (0, 255, 0), 2)
            cv2.putText(display_frame, "HAND DETECTED", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(display_frame, "NO HAND", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Display instructions
        cv2.putText(display_frame, f"Sign: {sign_name}", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(display_frame, f"Recorded: {collected}/{num_videos}", (10, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(display_frame, "Press SPACE to record, Q to quit", (10, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow('Data Collection', display_frame)

        key = cv2.waitKey(1) & 0xFF

        # Record on SPACE if hand detected
        if key == ord(' ') and hand_detected:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

            # Save frame
            video_path = f'datasets/raw_videos/{sign_name}_{collected}_{timestamp}.jpg'
            cv2.imwrite(video_path, frame)

            # Save simple metadata (coordinates of hand region)
            if contour is not None:
                x, y, w, h = cv2.boundingRect(contour)
                M = cv2.moments(contour)
                cx = int(M['m10'] / M['m00']) if M['m00'] > 0 else 0
                cy = int(M['m01'] / M['m00']) if M['m00'] > 0 else 0

                metadata = {
                    'sign': sign_name,
                    'timestamp': timestamp,
                    'hand_bbox': {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)},
                    'hand_center': {'x': cx, 'y': cy},
                    'area': float(cv2.contourArea(contour))
                }
            else:
                metadata = {
                    'sign': sign_name,
                    'timestamp': timestamp,
                    'hand_bbox': None,
                    'hand_center': None,
                    'area': 0
                }

            json_path = f'datasets/raw_videos/{sign_name}_{collected}_{timestamp}.json'
            with open(json_path, 'w') as f:
                json.dump(metadata, f, indent=2)

            collected += 1
            print(f"✓ Recorded {collected}/{num_videos}")

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n✓ Completed collecting {collected} videos for '{sign_name}'")


# Main
if __name__ == "__main__":
    signs = [
        "hello",
        "thank_you",
        "goodbye",
        "yes",
        "no",
        "water",
        "eat",
        "help",
        "love",
        "sorry"
    ]

    print("Myanmar Sign Language Data Collection")
    print("(OpenCV-based, no MediaPipe)")
    print("======================================")

    for sign in signs:
        input(f"\nPress ENTER when ready to collect '{sign}'...")
        collect_sign_data(sign, num_videos=20)

    print("\n✓ Data collection complete!")
    print("Data saved to: datasets/raw_videos/")
