# generate_dataset.py
import os
import cv2
import numpy as np
import pandas as pd
import random
import json
from tqdm import tqdm

OUT_DIR = "dataset"
CSV_PATH = "color_dataset.csv"
IMG_W, IMG_H = 128, 128
SAMPLES_PER_CLASS = 300
random.seed(42)
np.random.seed(42)

classes = [
    "red","green","blue","black","white",
    "brown","pink","purple","orange","grey","yellow"
]

# HSV ranges in OpenCV scale (H:0-179, S:0-255, V:0-255)
# For red we include two ranges (wrap-around)
hsv_ranges = {
    "red":    [ (0,10,150,255,80,255), (170,179,150,255,80,255) ],
    "green":  [ (35,85,100,255,60,255) ],
    "blue":   [ (90,130,100,255,60,255) ],
    "black":  [ (0,179,0,80,0,60) ],
    "white":  [ (0,179,0,40,200,255) ],
    "brown":  [ (5,25,80,255,30,160) ],
    "pink":   [ (150,170,80,255,120,255) ],
    "purple": [ (130,155,100,255,60,255) ],
    "orange": [ (8,22,150,255,120,255) ],
    "grey":   [ (0,179,0,80,30,200) ],
    "yellow": [ (20,35,150,255,120,255) ]
}

os.makedirs(OUT_DIR, exist_ok=True)
rows = []

def sample_hsv_for(cls):
    segments = hsv_ranges[cls]
    seg = random.choice(segments)
    h = random.randint(seg[0], seg[1])
    s = random.randint(seg[2], seg[3])
    v = random.randint(seg[4], seg[5])
    return int(h), int(s), int(v)

for cls in classes:
    class_dir = os.path.join(OUT_DIR, cls)
    os.makedirs(class_dir, exist_ok=True)

    for i in tqdm(range(SAMPLES_PER_CLASS), desc=f"gen {cls}"):
        h, s, v = sample_hsv_for(cls)
        hsv_color = np.uint8([[[h, s, v]]])
        bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0,0].tolist()
        img = np.full((IMG_H, IMG_W, 3), bgr_color, dtype=np.uint8)

        # Random shapes to increase variation
        for _ in range(random.randint(0,3)):
            shape = random.choice(['rect','circle'])
            color_var = [max(0, min(255, c + random.randint(-40,40))) for c in bgr_color]
            if shape == 'rect':
                x1 = random.randint(0, IMG_W-1); y1 = random.randint(0, IMG_H-1)
                x2 = random.randint(0, IMG_W-1); y2 = random.randint(0, IMG_H-1)
                cv2.rectangle(img, (x1,y1), (x2,y2), tuple(color_var), -1)
            else:
                center = (random.randint(0, IMG_W-1), random.randint(0, IMG_H-1))
                radius = random.randint(5, 30)
                cv2.circle(img, center, radius, tuple(color_var), -1)

        # Add Gaussian noise and random brightness
        noise = np.random.normal(0, 10, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        factor = random.uniform(0.7, 1.2)
        hsv[:,:,2] = np.clip(hsv[:,:,2] * factor, 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        fname = f"{cls}_{i:03d}.jpg"
        fpath = os.path.join(class_dir, fname)
        cv2.imwrite(fpath, img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        mean_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).mean(axis=(0,1))
        rows.append([os.path.join(cls, fname), int(mean_hsv[0]), int(mean_hsv[1]), int(mean_hsv[2]), cls])

# Save CSV
df = pd.DataFrame(rows, columns=["filename","H","S","V","label"])
df.to_csv(CSV_PATH, index=False)

# Save classes and centroids (mean HSV per class)
with open("classes.json", "w") as f:
    json.dump(classes, f, indent=2)

centroids = df.groupby("label")[["H","S","V"]].mean().round(1).to_dict(orient="index")
# centroids is like {'red': {'H': 2.5, 'S': 180.1, 'V': 200.2}, ...}
with open("centroids.json", "w") as f:
    json.dump(centroids, f, indent=2)

print("Done. Dataset saved under 'dataset/'. CSV:", CSV_PATH, "centroids.json created.")
