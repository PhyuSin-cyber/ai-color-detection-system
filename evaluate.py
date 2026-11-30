# evaluate.py
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd

MODEL_PATH = "color_cnn_mobilenet.h5"
DATA_DIR = "dataset"
IMG_SIZE = (128,128)
BATCH_SIZE = 32

model = tf.keras.models.load_model(MODEL_PATH)
with open("classes.json","r") as f:
    classes = json.load(f)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.18,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

y_true = []
y_pred = []

for images, labels in val_ds:
    preds = model.predict(images, verbose=0)
    y_pred.extend(np.argmax(preds, axis=1).tolist())
    y_true.extend(labels.numpy().tolist())

print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=classes))

cm = confusion_matrix(y_true, y_pred)
df_cm = pd.DataFrame(cm, index=classes, columns=classes)
print("Confusion Matrix:")
print(df_cm)
