# ASL Detection & Classification

Live webcam app that detects a hand and reads the ASL fingerspelling sign (A-Z) in real time.

## Setup

```
pip install -r requirements.txt
```

## Run

```
streamlit run app.py
```

Model weights (hand detector + classifier) download automatically on first run.

## How it works

1. **Detect** - MediaPipe Hands finds the hand in each webcam frame.
2. **Classify** - the chosen model (sidebar) reads the letter from the cropped hand.
3. **Hold to lock** - a sign must stay steady for ~0.5s before it's added to the transcript, so it reads whole words, not flickering single frames.
4. **Transcript** - committed letters build up on screen. Hold the `space` sign for a space, `del` to erase, or use the buttons.

## Classifier options (sidebar)

| Option | Size | Speed | Notes |
|---|---|---|---|
| Ultra-light - TinyCNN | 92KB | fastest | letters only, weakest to new hands/lighting |
| Light - ResNet50 (default) | ~100MB | fast | letters + space/del |
| Heavy - SigLIP2 | ~354MB | slow on CPU | most accurate, needs a strong CPU/GPU |
| Upload custom CNN (.pt) | - | - | your own weights, must match `CustomCNN` in `app.py` |

Digits (0-9) aren't supported by any of the built-in classifiers - letters only.

## Folder structure

```
app.py              Streamlit app (entry point)
requirements.txt
notebooks/           Model training notebooks (YOLO hand detector, custom CNN - superseded by app.py's pretrained models)
scripts/capture.py    Webcam dataset capture helper
docs/                Project write-up, report, reference image
models/              Downloaded/local model weights (gitignored)
results/             Training metrics from notebooks (gitignored)
```

---
Built with some help from GitHub Copilot.
