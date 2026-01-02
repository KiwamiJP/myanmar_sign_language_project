# 02_data_preprocessing/preprocess.py

import cv2
import os
import json
import numpy as np
import pandas as pd
from pathlib import Path


def extract_hand_features(frame, json_path):
    """
    Extract hand features from saved frame and JSON.
    Since we used OpenCV hand detection, use bounding box + area.
    """
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)

        # Extract features from hand detection data
        bbox = data.get('hand_bbox', {})
        center = data.get('hand_center', {})
        area = data.get('area', 0)
        sign = data.get('sign', 'unknown')

        if bbox and center:
            # Create feature vector (84 values for consistency)
            features = [
                bbox.get('x', 0),
                bbox.get('y', 0),
                bbox.get('w', 0),
                bbox.get('h', 0),
                center.get('x', 0),
                center.get('y', 0),
                area,
            ]

            # Pad to 84 values to match expected format
            features = features + [0] * (84 - len(features))

            return features[:84], sign
    except Exception as e:
        print(f"Error processing {json_path}: {e}")

    return None, None


def create_training_dataset():
    """
    Convert collected data into training CSV.
    Output: training_data.csv with columns [feature_0, feature_1, ..., label]
    """

    # Correct paths: inside project root
    raw_videos_path = 'datasets/raw_videos'
    processed_path = 'datasets/processed'

    os.makedirs(processed_path, exist_ok=True)

    training_data = []
    labels = []

    # Get all JSON files
    json_files = sorted(Path(raw_videos_path).glob('*.json'))

    print(f"Found {len(json_files)} JSON files to process...")

    for json_file in json_files:
        print(f"Processing: {json_file}")

        # Find corresponding image
        image_file = json_file.with_suffix('.jpg')

        if not image_file.exists():
            print(f"  ✗ Image not found for {json_file.name}")
            continue

        # Read image
        frame = cv2.imread(str(image_file))

        if frame is None:
            print(f"  ✗ cv2.imread failed for {image_file}")
            continue

        # Extract features
        features, sign = extract_hand_features(frame, json_file)

        if features is not None:
            training_data.append(features)
            labels.append(sign)
            print(f"  ✓ Added sample with label: {sign}")
        else:
            print(f"  ✗ Failed to extract features from {json_file.name}")

    # Create DataFrame
    if training_data:
        columns = [f'feature_{i}' for i in range(84)]
        df = pd.DataFrame(training_data, columns=columns)
        df['label'] = labels

        # Save to CSV
        output_file = f'{processed_path}/training_data.csv'
        df.to_csv(output_file, index=False)

        print(f"\n{'='*50}")
        print(f"✓ Training data created: {output_file}")
        print(f"Total samples: {len(df)}")
        print(f"Unique signs: {df['label'].nunique()}")
        print(f"Sign distribution:\n{df['label'].value_counts()}")
        print(f"{'='*50}")

        return df
    else:
        print("No training data created. Check your JSON/image files.")
        return None


if __name__ == "__main__":
    print("Myanmar Sign Language Data Preprocessing")
    print("=========================================")
    print("CWD:", os.getcwd())
    print("Expecting JSON in: datasets/raw_videos")
    from glob import glob
    print("Existing JSON files there:")
    print(glob("datasets/raw_videos/*.json"))

    df = create_training_dataset()

    if df is not None:
        print("\n✓ Data preprocessing complete!")
        print(f"Ready for training with {len(df)} samples")
