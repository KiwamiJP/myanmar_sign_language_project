# 03_training/train_model.py

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models

print("TensorFlow version:", tf.__version__)
print("Keras version:", keras.__version__)


def load_data(csv_path="datasets/processed/training_data.csv"):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Training data CSV not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"Loaded CSV shape: {df.shape}")

    X = df.drop("label", axis=1).values.astype(np.float32)
    y_labels = df["label"].values

    # One-class: all targets = 1.0
    y = np.ones((len(y_labels),), dtype=np.float32)

    return X, y, y_labels


def build_model(input_dim: int):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


def main():
    print("Myanmar Sign Language - Training (hello only)")
    print("=" * 50)

    # Load data
    X, y, y_labels = load_data()
    print(f"Total samples: {len(X)}")
    print(f"Features shape: {X.shape}")
    print(f"Labels: {set(y_labels)}")

    # Split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    print(f"Train: {X_train_scaled.shape}, Val: {X_val_scaled.shape}")

    # Build & train model
    model = build_model(X.shape[1])
    print("\nModel summary:")
    model.summary()

    history = model.fit(
        X_train_scaled, y_train,
        epochs=50,
        batch_size=4,
        validation_data=(X_val_scaled, y_val),
        verbose=1,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=10, restore_best_weights=True
            )
        ]
    )

    # Evaluate
    loss, acc = model.evaluate(X_val_scaled, y_val, verbose=0)
    print(f"\nFinal val loss: {loss:.4f}, accuracy: {acc:.4f}")

    # Save FIXED - multiple formats
    os.makedirs("models", exist_ok=True)

    # Save as .keras (primary)
    model.save("models/hello_oneclass_model.keras", overwrite=True)

    # Save as .h5 (backup)
    model.save("models/hello_oneclass_model.h5")

    # Save scaler
    np.save("models/scaler_mean.npy", scaler.mean_.astype(np.float32))
    np.save("models/scaler_scale.npy", scaler.scale_.astype(np.float32))

    print("\n✓ SAVED FILES:")
    print("  models/hello_oneclass_model.keras")
    print("  models/hello_oneclass_model.h5")
    print("  models/scaler_mean.npy")
    print("  models/scaler_scale.npy")
    print("\nReady for testing!")


if __name__ == "__main__":
    main()
