# DeepShield

DeepShield is a deepfake video detection application built around a hybrid **CNN + LSTM** architecture. Instead of looking at single video frames in isolation, it extracts spatial features from individual frames with a Convolutional Neural Network and models temporal consistency across sequences with an LSTM to catch subtle motion artifacts.

## What's in This Repo

- `app.py` — Main application script for running inference and testing videos.
- `requirements.txt` — Python dependencies needed to run the project.
- **Releases (`Model Weights`)** — Pretrained model weights packaged under the GitHub [Releases](https://github.com/AyushB04/DeepShield/releases) tab.

## Quick Setup

1. **Clone the repository**
   ```bash
   git clone [https://github.com/AyushB04/DeepShield.git](https://github.com/AyushB04/DeepShield.git)
   cd DeepShield
