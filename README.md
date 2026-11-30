# AI-Based Real-Time Color Detection System

A real-time computer vision and deep learning application built with **Python**, **OpenCV**, and **TensorFlow/Keras (MobileNet CNN)** to detect, track, and classify 11 distinct colors from live camera feeds. Showcased at the Info Myanmar College / Edinburgh Napier University Project Exhibition.

## Key Features
- **Hybrid Color Classification:** Combines deep learning predictions (`color_cnn_mobilenet.h5`) with color centroid matching (`centroids.json`) for stable real-time recognition.
- **11 Supported Color Classes:** Accurately identifies `black`, `blue`, `brown`, `green`, `grey`, `orange`, `pink`, `purple`, `red`, `white`, and `yellow`.
- **End-to-End ML Pipeline:** Includes scripts for synthetic dataset generation, MobileNet transfer learning, model evaluation, and live webcam inference.

## Project Structure
- `realtime_detect_hybrid.py` — Main script for real-time webcam color detection and labeling.
- `train_transfer.py` — Transfer learning training pipeline using MobileNet architecture.
- `evaluate.py` — Evaluates trained model accuracy and classification performance.
- `generate_dataset.py` — Generates labeled training/testing color image datasets.
- `color_cnn_mobilenet.h5` — Pre-trained MobileNet CNN model weights.
- `centroids.json` & `classes.json` — Color cluster centroids and class index mappings.
- `color_dataset.csv` — Tabular color feature dataset.
- `requirements.txt` — Python dependencies required to run the project.

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/PhyuSin-cyber/ai-color-detection-system.git
   cd ai-color-detection-system
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run live color detection:**
   ```bash
   python realtime_detect_hybrid.py
   ```
