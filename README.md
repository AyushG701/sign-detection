# ASL Detection & Classification

Real-time webcam app that reads ASL fingerspelling (A-Z) from a hand sign and builds it into a spoken/written transcript - letting someone sign a word and have it read out loud or typed on screen.

## Why

Fingerspelling lets a person spell out words letter-by-letter using one hand - useful for names, places, or any word without its own ASL sign. This app detects that spelling live and turns it into text and speech, so someone who can hear but doesn't know ASL can understand it.

*Scope note: this covers the static fingerspelling alphabet only, not full ASL (which also uses motion, two hands, and facial grammar for whole words/sentences).*

## How it works

```
Webcam frame
    │
    ▼
MediaPipe Hands  ──►  finds the hand, 21 landmark points
    │
    ▼
Classifier (pick one, see below)  ──►  reads the letter
    │
    ▼
Hold-to-lock  ──►  sign must stay steady ~0.5s before it counts
    │
    ▼
Transcript  ──►  builds up on screen, optionally spoken aloud
```

- **Detect**: MediaPipe Hands (Google, pretrained) finds the hand every frame.
- **Classify**: the selected model reads the letter from either the cropped hand image or its landmark geometry.
- **Hold to lock**: a sign must read the same way for about half a second before it's accepted - filters out noise/transitions between letters, so it spells whole words instead of flickering single frames.
- **Transcript**: committed letters build up live. Hold the `space` sign for a space, `del` to erase (model-dependent), or use the on-screen buttons. An optional toggle speaks each letter aloud as it locks in.

## Classifier options (sidebar)

Multiple classifiers are swappable live, no restart needed - useful for comparing accuracy vs. speed on different hardware.

| Option | Size | Approach | Notes |
|---|---|---|---|
| Landmark MLP | 450KB | hand geometry (landmarks) | ignores background/lighting, letters + space/del |
| Ultra-light - TinyCNN | 92KB | pixels | fastest, letters only |
| Light - ResNet50 (default) | ~100MB | pixels | letters + space/del |
| Heavy - SigLIP2 | ~354MB | pixels | most accurate, needs a strong CPU/GPU (~4-5fps on CPU) |
| Our Custom CNN | 1.7MB | pixels | the project's own trained model - only one with 0-9 digit support |
| Upload custom CNN (.pt) | - | pixels | your own weights, must match `CustomCNN` in `app.py` |

Digits (0-9) are only supported by "Our Custom CNN" - every other option is letters only.

### Why a custom CNN beat off-the-shelf transfer learning (early model search)

Before landing on the current pipeline, several standard architectures were trained and compared on the same dataset:

| Model | Test Accuracy | Params (M) | Checkpoint | Throughput (img/s) |
|---|---|---|---|---|
| VGG16 | 66.8% | 134.4 | 512.7 MB | 174 |
| AlexNet | 76.0% | 57.2 | 218.0 MB | 2343 |
| ResNet18 | 85.1% | 11.2 | 42.8 MB | 905 |
| **Custom CNN** | **96.0%** | **2.9** | **10.9 MB** | **2452** |

The custom, purpose-built CNN won on every axis - smallest, fastest, and most accurate - which is why it's still in the lineup today instead of a bigger pretrained net. (Full numbers: `results/model_comparison.csv`.)

## Setup

```
pip install -r requirements.txt
```

## Run

```
streamlit run app.py
```

Model weights download automatically on first run (except "Our Custom CNN", which ships in the repo).

## Known limitations

- Letters only for most options - no digits except "Our Custom CNN".
- Static signs only - no motion-based letters, no two-handed signs, no facial grammar (so not full ASL).
- Accuracy depends on camera/lighting; pixel-based classifiers are more sensitive to this than the Landmark MLP.
- "Heavy" (SigLIP2) needs real CPU/GPU power - it will visibly lag on a weak machine.

## Folder structure

```
app.py              Streamlit app (entry point)
requirements.txt
notebooks/           Model training notebooks (YOLO hand detector, custom CNN)
scripts/capture.py   Webcam dataset capture helper
docs/                Project write-up, report, reference image
models/              Downloaded/local model weights (gitignored, except custom_cnn.pt)
results/             Training metrics from the early model search
```

---
Built with some help from GitHub Copilot.
