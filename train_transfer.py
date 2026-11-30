import json
import tensorflow as tf
from tensorflow.keras import layers, models
import os

# ==== Configurations ====
DATA_DIR = "dataset"
BATCH_SIZE = 32
IMG_SIZE = (128, 128)
EPOCHS = 20
SEED = 123

# ==== Load Dataset ====
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.18,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.18,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
print("Classes:", class_names)

# Save class names
with open("classes.json", "w") as f:
    json.dump(class_names, f, indent=2)

# Prefetch for performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# ==== Build Model (Transfer Learning with MobileNetV2) ====
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    include_top=False,
    weights="imagenet",
    pooling="avg"
)
base_model.trainable = False  # Freeze base model

# Input & preprocessing layers
inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
x = layers.Rescaling(1.0 / 255)(inputs)  # ✅ Updated (no experimental) Normalization
x = layers.RandomFlip("horizontal")(x)
x = layers.RandomRotation(0.08)(x)

# Base model feature extraction
x = base_model(x, training=False)
x = layers.Dropout(0.4)(x)

# Output layer
outputs = layers.Dense(len(class_names), activation="softmax")(x)

model = models.Model(inputs, outputs)

# Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()

# ==== Callbacks ====
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "color_cnn_mobilenet.h5",
        save_best_only=True,
        monitor="val_accuracy",
        mode="max"
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=6,
        restore_best_weights=True
    )
]

# ==== Initial Training ====
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ==== Fine-tuning ====
base_model.trainable = True
fine_tune_at = len(base_model.layers) - 30
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=8,
    callbacks=callbacks
)

print("✅ Training complete. Model saved to color_cnn_mobilenet.h5")
