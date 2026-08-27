# DeepGuard AI 🛡️

> **Real-time AI-Powered Deepfake Forensic Detection Platform**

DeepGuard AI analyzes images and videos to detect manipulated media and deepfakes using **EfficientNet-B0** fine-tuned on the **FaceForensics++** dataset, complete with facial warping, lip-sync mismatch, and sensor-noise forensic signal evaluation.

---

## ✨ Key Features

- **Multi-Modal Detection**: Supports images (`.jpg`, `.png`, `.webp`, `.bmp`, `.gif`) and videos (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`) with multi-frame forensic aggregation.
- **Deep Forensic Signals**:
  - 🎭 **Face Warping** — Detects GAN boundary distortions around key facial landmarks.
  - 🎙️ **Lip-Sync Mismatch** — Identifies mouth movement & phoneme deviations.
  - 🌊 **Noise Inconsistency** — Evaluates sensor-noise variance between foreground and background.
- **Cryptographic File Hashing**: Computes SHA-256 digests for media integrity verification.
- **Modern Glassmorphic Web UI**: Responsive interface with real-time analysis animation, dark mode aesthetics, and scan history.
- **Graceful Fallback**: Built-in simulation fallback when running without local model checkpoints.

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.10+
- PyTorch & Torchvision

### 2. Installation
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd deepguard-ai
pip install -r requirements.txt
```

### 3. Run the Application
```bash
python app.py
```
Open your browser and navigate to: **[http://localhost:5000](http://localhost:5000)**

---

## 🛠️ Project Structure

```
├── app.py              # Flask REST API backend & static server
├── model.py            # EfficientNet-B0 neural network & inference logic
├── train.py            # FaceForensics++ training & fine-tuning script
├── utils.py            # Image preprocessing, hashing & forensic signals
├── index.html          # Web frontend UI
├── style.css           # Modern styling & design system
├── script.js           # Frontend client & API communication
├── requirements.txt    # Python dependencies
└── .gitignore          # Git exclusion rules
```

---

## 🧠 Model Training

To train the EfficientNet-B0 model on the FaceForensics++ dataset:

```bash
python train.py --epochs 15 --batch-size 32 --lr 1e-4
```
Trained weights will be saved as `model.pth` and automatically loaded by `app.py`.

---

## 📜 License
MIT License
