
import os
import time
import threading
import urllib.request
from collections import deque, Counter

import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models as tv_models
from huggingface_hub import hf_hub_download

import mediapipe as mp
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
import av

from PIL import Image

import numpy as np
import cv2

HAND_LANDMARKER_MODEL_PATH = "models/hand_landmarker.task"
HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def ensure_hand_landmarker_model():
    """Download Google's free, pretrained MediaPipe hand-landmark model once."""

    if os.path.exists(HAND_LANDMARKER_MODEL_PATH):
        return

    os.makedirs(os.path.dirname(HAND_LANDMARKER_MODEL_PATH), exist_ok=True)

    urllib.request.urlretrieve(
        HAND_LANDMARKER_MODEL_URL,
        HAND_LANDMARKER_MODEL_PATH
    )

# STREAMLIT CONFIGURATION

st.set_page_config(
    page_title="ASL Detection & Classification",
    page_icon="",
    layout="wide"
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Pretrained classifier: Abuzaid01/asl-sign-language-classifier (ResNet50,
# fine-tuned on the Kaggle ASL Alphabet dataset). No 0-9 digits, but it has
# dedicated "space" and "del" signs, which the transcript logic below uses
# directly instead of needing manual buttons for every letter.
CLASSIFIER_REPO = "Abuzaid01/asl-sign-language-classifier"

classes = (
    [chr(i) for i in range(ord("A"), ord("Z") + 1)]
    + ["del", "nothing", "space"]
)

num_classes = len(classes)


# RESNET50 ASL CLASSIFIER ARCHITECTURE
# (matches Abuzaid01/asl-sign-language-classifier's model.py exactly, since
# its checkpoint is a plain torchvision ResNet50 state dict, not a
# standard Hugging Face architecture)


class ASLResNet(nn.Module):

    def __init__(self, num_classes):
        super(ASLResNet, self).__init__()

        self.model = tv_models.resnet50(weights=None)

        num_features = self.model.fc.in_features

        self.model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.model(x)


# LOAD CLASSIFIER


@st.cache_resource
def load_cnn():

    ensure_hand_landmarker_model()

    weights_path = hf_hub_download(
        CLASSIFIER_REPO,
        "pytorch_model.bin"
    )

    cnn = ASLResNet(num_classes)

    weights = torch.load(
        weights_path,
        map_location=device
    )

    cnn.load_state_dict(weights)

    cnn.to(device)
    cnn.eval()

    return cnn


cnn_model = load_cnn()


# CNN PREPROCESSING


transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# CLASSIFY DETECTED HAND

def classify_hand(hand_bgr):

    # OpenCV BGR → RGB
    hand_rgb = cv2.cvtColor(
        hand_bgr,
        cv2.COLOR_BGR2RGB
    )

    # Convert to PIL
    hand_pil = Image.fromarray(
        hand_rgb
    )

    # Preprocess
    tensor = transform(
        hand_pil
    )

    tensor = tensor.unsqueeze(0)
    tensor = tensor.to(device)

    # Prediction
    with torch.no_grad():

        output = cnn_model(
            tensor
        )

        probabilities = torch.softmax(
            output,
            dim=1
        )

        confidence, prediction = torch.max(
            probabilities,
            dim=1
        )

    predicted_class = classes[
        prediction.item()
    ]

    confidence = confidence.item()

    return (
        predicted_class,
        confidence
    )


# HAND BOUNDING BOX FROM MEDIAPIPE LANDMARKS

def landmarks_to_box(hand_landmarks, width, height, padding=0.25):

    xs = [lm.x for lm in hand_landmarks]
    ys = [lm.y for lm in hand_landmarks]

    x1, x2 = min(xs) * width, max(xs) * width
    y1, y2 = min(ys) * height, max(ys) * height

    box_w = x2 - x1
    box_h = y2 - y1

    x1 -= box_w * padding
    x2 += box_w * padding
    y1 -= box_h * padding
    y2 += box_h * padding

    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(width, int(x2))
    y2 = min(height, int(y2))

    return x1, y1, x2, y2


# DETECT HAND(S) AND CLASSIFY

def process_frame(hands_detector, image_bgr, timestamp_ms, classification_conf=0.5):

    height, width = image_bgr.shape[:2]

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    results = hands_detector.detect_for_video(mp_image, timestamp_ms)

    output_image = image_bgr.copy()

    predictions = []

    if not results.hand_landmarks:
        return output_image, predictions

    for hand_landmarks in results.hand_landmarks:

        x1, y1, x2, y2 = landmarks_to_box(
            hand_landmarks, width, height
        )

        hand_crop = output_image[y1:y2, x1:x2]

        if hand_crop.size == 0:
            continue

        # CNN classification
        label, confidence = classify_hand(hand_crop)

        if label == "nothing" or confidence < classification_conf:
            label = "Uncertain"

        predictions.append({
            "label": label,
            "confidence": confidence
        })

        cv2.rectangle(
            output_image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        text = f"{label} {confidence * 100:.1f}%"

        cv2.putText(
            output_image,
            text,
            (x1, max(y1 - 10, 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    return output_image, predictions


# SHARED, THREAD-SAFE SETTINGS FOR THE LIVE VIDEO PROCESSOR
# (sidebar sliders run on the main Streamlit thread; recv() runs on the
# webrtc worker thread, so settings are handed over through this object)

class SharedSettings:

    def __init__(self):
        self.lock = threading.Lock()
        self.detection_conf = 0.5
        self.classification_conf = 0.5

    def update(self, detection_conf, classification_conf):
        with self.lock:
            self.detection_conf = detection_conf
            self.classification_conf = classification_conf

    def get(self):
        with self.lock:
            return self.detection_conf, self.classification_conf


if "shared_settings" not in st.session_state:
    st.session_state.shared_settings = SharedSettings()

shared_settings = st.session_state.shared_settings


# SHARED TRANSCRIPT
# (built up letter-by-letter from stable signs, not individual sign images)

class SharedTranscript:

    def __init__(self):
        self.lock = threading.Lock()
        self.text = ""

    def append_letter(self, letter):
        with self.lock:
            self.text += letter

    def add_space(self):
        with self.lock:
            self.text += " "

    def backspace(self):
        with self.lock:
            self.text = self.text[:-1]

    def clear(self):
        with self.lock:
            self.text = ""

    def get(self):
        with self.lock:
            return self.text


if "shared_transcript" not in st.session_state:
    st.session_state.shared_transcript = SharedTranscript()

shared_transcript = st.session_state.shared_transcript

# How many consecutive frames a sign must hold (and how many of them must
# agree) before a letter is "locked in" to the transcript. At a typical
# webcam frame rate this is roughly half a second of a steady, held sign.
SIGN_HOLD_FRAMES = 12
SIGN_HOLD_AGREEMENT = 9


def build_hand_landmarker(detection_conf):

    options = mp_vision.HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=HAND_LANDMARKER_MODEL_PATH
        ),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=detection_conf,
        min_tracking_confidence=0.5
    )

    return mp_vision.HandLandmarker.create_from_options(options)


class ASLVideoProcessor(VideoProcessorBase):

    def __init__(self):
        self.start_time = time.monotonic()
        self.detection_conf = None
        self.hands_detector = None

        # Letter-hold state: a sign only reaches the transcript once it has
        # been read the same way for SIGN_HOLD_AGREEMENT out of the last
        # SIGN_HOLD_FRAMES frames. The lock then blocks that same letter
        # from repeating until the hand is dropped and shown again, so
        # holding one sign doesn't spam the transcript.
        self.buffer = deque(maxlen=SIGN_HOLD_FRAMES)
        self.locked_label = None

    def recv(self, frame):

        image_bgr = frame.to_ndarray(format="bgr24")

        detection_conf, classification_conf = shared_settings.get()

        # The Tasks API bakes the confidence into the detector at creation
        # time, so rebuild it only when the slider actually changes.
        if detection_conf != self.detection_conf:
            self.detection_conf = detection_conf
            self.hands_detector = build_hand_landmarker(detection_conf)

        timestamp_ms = int((time.monotonic() - self.start_time) * 1000)

        output_image, predictions = process_frame(
            self.hands_detector,
            image_bgr,
            timestamp_ms,
            classification_conf=classification_conf
        )

        self._update_transcript(predictions)

        return av.VideoFrame.from_ndarray(output_image, format="bgr24")

    def _update_transcript(self, predictions):

        if not predictions:
            # Hand left the frame: release the lock so the next sign
            # (even if it's the same letter again) can be committed.
            self.buffer.clear()
            self.locked_label = None
            return

        label = predictions[0]["label"]

        if label == "Uncertain":
            self.buffer.clear()
            return

        self.buffer.append(label)

        if len(self.buffer) < SIGN_HOLD_FRAMES:
            return

        most_common, count = Counter(self.buffer).most_common(1)[0]

        if count >= SIGN_HOLD_AGREEMENT and most_common != self.locked_label:

            if most_common == "space":
                shared_transcript.add_space()
            elif most_common == "del":
                shared_transcript.backspace()
            else:
                shared_transcript.append_letter(most_common)

            self.locked_label = most_common
            self.buffer.clear()


# STREAMLIT UI

st.title(
    "ASL Detection and Classification"
)

st.write(
    "Live webcam feed. MediaPipe Hands detects the hand in real time, "
    "a pretrained ResNet50 classifier reads the fingerspelled letter, "
    "and each sign is held briefly before it's added to the transcript "
    "below — so you spell out whole words, not just single signs. "
    "Hold the 'space' sign to add a space, or 'del' to erase the last "
    "letter. Letters A-Z only; digits 0-9 aren't supported by this "
    "classifier."
)


# SIDEBAR CONTROLS

st.sidebar.header("Detection settings")

detection_conf = st.sidebar.slider(
    "Hand detection confidence (MediaPipe)",
    min_value=0.1,
    max_value=0.9,
    value=0.5,
    step=0.05
)

classification_conf = st.sidebar.slider(
    "Minimum classification confidence",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.05,
    help="Predictions below this are shown as 'Uncertain' instead of a letter/digit."
)

shared_settings.update(detection_conf, classification_conf)


# LIVE WEBCAM

st.header("Live Webcam")

webrtc_ctx = webrtc_streamer(
    key="asl-detection",
    video_processor_factory=ASLVideoProcessor,
    rtc_configuration=RTCConfiguration(
        {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
    ),
    media_stream_constraints={"video": True, "audio": False},
)


# TRANSCRIPT

st.header("Transcript")

transcript_placeholder = st.empty()

col_space, col_backspace, col_clear = st.columns(3)

with col_space:
    if st.button("Add space"):
        shared_transcript.add_space()

with col_backspace:
    if st.button("Backspace"):
        shared_transcript.backspace()

with col_clear:
    if st.button("Clear"):
        shared_transcript.clear()

transcript_placeholder.markdown(
    f"## {shared_transcript.get() or '_(nothing signed yet)_'}"
)

# Keep the transcript live while the stream is running: webrtc_streamer
# processes frames on its own background thread, so the main script needs
# to keep polling the shared transcript and redraw it.
if webrtc_ctx.state.playing:
    while webrtc_ctx.state.playing:
        transcript_placeholder.markdown(
            f"## {shared_transcript.get() or '_(nothing signed yet)_'}"
        )
        time.sleep(0.3)
