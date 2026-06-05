<div align="center">

<img src="src/assets/architecture.png" alt="DeepFake Detection Platform" width="100%"/>

# DeepFake Detection Platform

**AI-powered video authenticity analysis — upload, detect, and understand.**

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![React](https://img.shields.io/badge/React-18%2B-61DAFB?style=flat-square&logo=react&logoColor=black)](https://reactjs.org)
[![Flask](https://img.shields.io/badge/Flask-2.x-000000?style=flat-square&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

[Overview](#-overview) · [Features](#-features) · [Architecture](#-architecture) · [Setup](#-setup) · [Usage](#-usage) · [Dataset](#-dataset) · [Contributing](#-contributing)

</div>

---

## Overview

The **DeepFake Detection Platform** is a full-stack deep learning application that identifies manipulated videos with high confidence. It combines a ResNeXt50 visual backbone with an LSTM temporal classifier to capture both frame-level appearance cues and cross-frame temporal inconsistencies — the two signals most indicative of synthetic video generation.

Submit any MP4 video through the React frontend, and the system returns a **Real / Fake verdict** with a calibrated confidence score in seconds.

---

## Features

| Capability | Details |
|---|---|
| **End-to-end inference** | Upload → preprocess → predict in a single workflow |
| **Frame-level feature extraction** | ResNeXt50 backbone pretrained on ImageNet |
| **Temporal pattern modeling** | LSTM learns sequential inconsistencies across frames |
| **REST API** | Flask backend exposes a clean `/predict` endpoint |
| **Modern UI** | React frontend with drag-and-drop upload and live results |
| **Confidence scoring** | Outputs probability alongside binary classification |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        React Frontend (Port 3000)                   │
│              Upload MP4 → Display Real/Fake + Confidence            │
└─────────────────────────────┬───────────────────────────────────────┘
                              │  HTTP POST /predict
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      Flask Backend (Port 5000)                      │
│                                                                     │
│   ┌─────────────────┐    ┌──────────────────┐   ┌───────────────┐  │
│   │  Video Ingestion │ →  │ Frame Extraction  │ → │  ResNeXt50    │  │
│   │   (OpenCV)       │    │  (uniform sample) │   │  (features)   │  │
│   └─────────────────┘    └──────────────────┘   └───────┬───────┘  │
│                                                          │           │
│   ┌──────────────────────────────────────────────────────▼───────┐  │
│   │                    LSTM Classifier                            │  │
│   │           Temporal sequence → Real / Fake + Score            │  │
│   └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

> For the full system diagram, see [`src/assets/architecture.png`](src/assets/architecture.png).

---

## Project Structure

```
deepfake-detection/
│
├── full_pipeline.py          # Feature extraction, dataset build, LSTM training
├── app.py                    # Flask server — prediction API
│
├── src/                      # React frontend
│   ├── assets/
│   │   └── architecture.png  # System architecture diagram
│   └── ...
│
├── data/                     # Dataset root (not committed)
│   ├── Celeb-real/           # Authentic video clips
│   └── Celeb-synthesis/      # Synthetic (deepfake) video clips
│
├── features/                 # Extracted features + index.txt (runtime)
└── models/
    └── lstm_model.pt         # Trained LSTM weights (runtime)
```

---

## Setup

### Prerequisites

- Python **3.8+**
- Node.js **16+** and npm
- CUDA-capable GPU (recommended; CPU inference supported)

---

### 1 · Python Backend

#### Install dependencies

```bash
pip install torch torchvision flask flask-cors numpy pillow opencv-python
```

#### Prepare the dataset

Download [Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics) and organize it as follows:

```
data/
├── Celeb-real/          ← authentic video clips here
└── Celeb-synthesis/     ← deepfake video clips here
```

#### Run the training pipeline

```bash
python full_pipeline.py
```

This single command handles the complete training workflow:

1. Extracts frame-level features using ResNeXt50
2. Builds the training dataset and writes `features/index.txt`
3. Trains the LSTM classifier
4. Saves the trained model to `models/lstm_model.pt`

#### Start the backend server

```bash
python app.py
```

The REST API will be available at `http://127.0.0.1:5000/`.

---

### 2 · React Frontend

#### Install dependencies

```bash
cd src
npm install
```

#### Start the development server

```bash
npm start
```

The frontend will be available at `http://localhost:3000/`.

---

## Usage

Once both servers are running:

1. Open `http://localhost:3000/` in your browser.
2. Drag and drop (or browse to) any **MP4** video file.
3. Click **Predict**.
4. Review the verdict — **Real** or **Fake** — along with the confidence score.

---

## Dataset

This project uses **[Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics)**, a large-scale, high-quality deepfake dataset containing:

- **590** real celebrity interview videos sourced from YouTube
- **5,639** deepfake videos synthesized using an improved face-swap method
- High visual quality designed to challenge modern detection systems

> **Note:** The dataset is not included in this repository. Download it directly from the [official release](https://github.com/yuezunli/celeb-deepfakeforensics) and place it in the `data/` directory as described above.

---

## Key Components

### `full_pipeline.py`
Orchestrates the complete training workflow. Handles frame sampling, ResNeXt50 feature extraction, dataset indexing, LSTM training, and model serialization. Run once before serving predictions.

### `app.py`
A lightweight Flask server exposing a `/predict` POST endpoint. Receives a video file, runs it through the preprocessing and inference pipeline, and returns a JSON response with the classification result and confidence score.

### `src/`
React application providing the user interface. Communicates with `app.py` via the REST API and renders the prediction output with confidence visualization.

---

## Model Details

| Component | Specification |
|---|---|
| **Visual backbone** | ResNeXt50 (ImageNet pretrained) |
| **Temporal model** | LSTM |
| **Input** | MP4 video (uniformly sampled frames) |
| **Output** | Binary label (`real` / `fake`) + confidence score |
| **Training data** | Celeb-DF v2 |

---

## Contributing

Contributions are welcome. To get started:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

Please open an issue first for major changes to discuss the proposed approach.

---

## Credits

| Resource | Link |
|---|---|
| **Dataset** | [Celeb-DF v2 — Yuezun Li et al.](https://github.com/yuezunli/celeb-deepfakeforensics) |
| **Visual Backbone** | [ResNeXt50 — PyTorch Model Zoo](https://pytorch.org/vision/stable/models.html) |
| **Frontend** | [React](https://reactjs.org) |
| **Backend** | [Flask](https://flask.palletsprojects.com) |

---

<div align="center">

For questions, bug reports, or feature requests, please [open an issue](../../issues) or submit a pull request.

</div>
