"""Train and evaluate a fine-tuned VGG19 binary classifier for brain tumor MRI detection."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG19
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

ROOT_DIR = Path(__file__).resolve().parent
APP_DIR = ROOT_DIR / "BrainTumor Classification DL"
sys.path.insert(0, str(APP_DIR))

from preprocessing import IMAGE_SIZE, preprocess_mri_image  # noqa: E402

DATASET_DIR = ROOT_DIR / "dataset"
MODEL_OUTPUT_PATH = APP_DIR / "vgg_unfrozen.h5"
METRICS_OUTPUT_PATH = ROOT_DIR / "metrics_summary.json"
SEED = 42
BATCH_SIZE = 32

CLASS_MAP = {
    "Healthy": 0,      # tumor absent
    "Brain Tumor": 1,  # tumor present
}


def load_split_paths(split_dir: Path) -> tuple[list[str], list[int]]:
    """Collect image file paths and binary labels from a split directory."""
    paths: list[str] = []
    labels: list[int] = []
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}

    for class_name, label in CLASS_MAP.items():
        class_dir = split_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Expected class directory not found: {class_dir}")
        for entry in sorted(class_dir.iterdir()):
            if entry.is_file() and entry.suffix.lower() in valid_exts:
                paths.append(str(entry))
                labels.append(label)

    return paths, labels


def build_array_dataset(paths: list[str], labels: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Preprocess all images in a list of paths into NumPy arrays."""
    images = []
    valid_labels = []
    for path, label in zip(paths, labels):
        try:
            images.append(preprocess_mri_image(path, IMAGE_SIZE))
            valid_labels.append(label)
        except Exception as exc:
            print(f"Skipping unreadable image {path}: {exc}")

    return np.array(images, dtype=np.float32), np.array(valid_labels, dtype=np.float32)


def build_vgg19_model() -> tuple[tf.keras.Model, tf.keras.Model]:
    """Construct VGG19 transfer learning model with data augmentation."""
    augmentation = models.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomTranslation(0.05, 0.05),
            layers.RandomZoom(0.08),
        ],
        name="data_augmentation",
    )

    base_model = VGG19(
        include_top=False,
        weights="imagenet",
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    x = augmentation(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="vgg19_brain_tumor")
    return model, base_model


def main() -> None:
    tf.keras.utils.set_random_seed(SEED)
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

    train_paths_all, train_labels_all = load_split_paths(DATASET_DIR / "training_set")
    test_paths, test_labels = load_split_paths(DATASET_DIR / "test_set")

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_paths_all,
        train_labels_all,
        test_size=0.15,
        stratify=train_labels_all,
        random_state=SEED,
    )

    print(
        f"Dataset splits -> Train: {len(train_paths)}, "
        f"Val: {len(val_paths)}, Test: {len(test_paths)}"
    )

    print("Preprocessing images (grayscale -> Gaussian blur -> threshold -> contour crop -> VGG19 scale)...")
    x_train, y_train = build_array_dataset(train_paths, train_labels)
    x_val, y_val = build_array_dataset(val_paths, val_labels)
    x_test, y_test = build_array_dataset(test_paths, test_labels)

    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
    print(f"Computed class weights: {class_weight}")

    model, base_model = build_vgg19_model()

    # Stage 1: Train classification head with frozen VGG19 backbone
    print("\n--- Stage 1: Training classification head (frozen VGG19) ---")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    stage1_callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
    ]

    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=6,
        batch_size=BATCH_SIZE,
        class_weight=class_weight,
        callbacks=stage1_callbacks,
        verbose=1,
    )

    # Stage 2: Fine-tune VGG19 block5 layers
    print("\n--- Stage 2: Fine-tuning VGG19 block5 ---")
    base_model.trainable = True
    for layer in base_model.layers:
        layer.trainable = layer.name.startswith("block5")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    stage2_callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
        ModelCheckpoint(
            filepath=str(MODEL_OUTPUT_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=6,
        batch_size=BATCH_SIZE,
        class_weight=class_weight,
        callbacks=stage2_callbacks,
        verbose=1,
    )

    if not MODEL_OUTPUT_PATH.exists():
        model.save(str(MODEL_OUTPUT_PATH))

    # Load best checkpoint and evaluate on held-out test set
    best_model = tf.keras.models.load_model(str(MODEL_OUTPUT_PATH))
    test_loss, _, _ = best_model.evaluate(x_test, y_test, batch_size=BATCH_SIZE, verbose=0)
    y_prob = best_model.predict(x_test, batch_size=BATCH_SIZE, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "test_samples": int(len(y_test)),
        "loss": round(float(test_loss), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "auc_roc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    with open(METRICS_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Held-Out Test Set Evaluation ===")
    for key, val in metrics.items():
        print(f"{key}: {val}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Tumor Absent", "Tumor Present"]))


if __name__ == "__main__":
    main()
