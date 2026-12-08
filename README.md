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
2. **Classify** - A pretrained ResNet50 ([Abuzaid01/asl-sign-language-classifier](https://huggingface.co/Abuzaid01/asl-sign-language-classifier)) reads the letter from the cropped hand.
3. **Hold to lock** - A sign must stay steady for ~0.5s before it's added to the transcript, so it reads whole words, not flickering single frames.
4. **Transcript** - Committed letters build up on screen. Hold the `space` sign for a space, `del` to erase, or use the buttons.

Digits (0-9) aren't supported by the current classifier - letters only.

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
