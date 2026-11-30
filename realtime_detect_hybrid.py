import cv2
import numpy as np
import json
import tensorflow as tf

# --- Configurations ---
MODEL_PATH = "color_cnn_mobilenet.h5"
CLASSES_JSON = "classes.json"
CENTROIDS_JSON = "centroids.json"
CAM_INDEX = 1
BOX_WIDTH, BOX_HEIGHT = 200, 200  # fixed box size in pixels
CONF_THRESH = 0.60  # threshold to trust CNN prediction

# --- Helper functions ---
def load_centroids(path):
    with open(path, "r") as f:
        data = json.load(f)
    cents = {}
    for k, v in data.items():
        if isinstance(v, dict):
            cents[k] = (float(v["H"]), float(v["S"]), float(v["V"]))
        else:
            cents[k] = tuple(map(float, v))
    return cents

def hue_dist(a, b):
    diff = abs(a - b)
    return min(diff, 180 - diff)

def hsv_distance(hsv1, hsv2, wh=(0.6, 0.2, 0.2)):
    dh = hue_dist(hsv1[0], hsv2[0]) / 90.0
    ds = abs(hsv1[1] - hsv2[1]) / 255.0
    dv = abs(hsv1[2] - hsv2[2]) / 255.0
    return wh[0] * dh + wh[1] * ds + wh[2] * dv

def rule_based_gray(hsv):
    h, s, v = hsv
    if s < 30:
        if v < 60:
            return "black"
        elif v > 220:
            return "white"
        else:
            return "grey"
    return None

# --- Load model and references ---
model = tf.keras.models.load_model(MODEL_PATH)
with open(CLASSES_JSON, "r") as f:
    class_names = json.load(f)
centroids = load_centroids(CENTROIDS_JSON)

# --- Open camera ---
cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h0, w0 = frame.shape[:2]

    # Calculate fixed box coordinates centered in frame
    cx, cy = w0 // 2, h0 // 2
    x0 = max(cx - BOX_WIDTH // 2, 0)
    y0 = max(cy - BOX_HEIGHT // 2, 0)
    x1 = min(cx + BOX_WIDTH // 2, w0 - 1)
    y1 = min(cy + BOX_HEIGHT // 2, h0 - 1)

    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        # skip if crop invalid
        cv2.imshow("Fixed Box Color Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue

    # Compute mean HSV color in crop
    mean_hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).mean(axis=(0, 1))
    mean_hsv = (int(mean_hsv[0]), int(mean_hsv[1]), int(mean_hsv[2]))

    # Rule-based grayscale check
    gray_label = rule_based_gray(mean_hsv)
    if gray_label is not None:
        label = gray_label
        prob = 1.0
    else:
        # CNN prediction
        img = cv2.resize(crop, (128, 128))
        img_arr = img.astype("float32") / 255.0
        preds = model.predict(np.expand_dims(img_arr, axis=0), verbose=0)[0]
        idx = int(np.argmax(preds))
        prob = float(preds[idx])
        cnn_label = class_names[idx]

        if prob >= CONF_THRESH:
            label = cnn_label
        else:
            # fallback to nearest centroid by HSV distance
            best_c = None
            bestd = 999.0
            for cname, cent in centroids.items():
                d = hsv_distance(mean_hsv, cent)
                if d < bestd:
                    bestd = d
                    best_c = cname
            label = best_c if bestd < 0.9 else cnn_label

    # Draw fixed bounding box and label
    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
    cv2.putText(
        frame,
        f"{label} {prob:.2f}",
        (x0, max(20, y0 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    cv2.imshow("Fixed Box Color Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
