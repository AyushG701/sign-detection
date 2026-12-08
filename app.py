
import os
import time
import json
import html
import threading
import urllib.request
from collections import deque, Counter

import streamlit as st
import streamlit.components.v1 as components
import joblib
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models as tv_models
from huggingface_hub import hf_hub_download
from transformers import AutoImageProcessor, AutoModelForImageClassification
from ai_edge_litert.interpreter import Interpreter

import mediapipe as mp
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
import av

from PIL import Image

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


TINYCNN_MODEL_PATH = "models/asl_tinycnn_int8.tflite"
TINYCNN_MODEL_URL = (
    "https://huggingface.co/satvik4577/asl-alphabet-tinycnn-int8/"
    "resolve/main/asl_int8.tflite"
)


def ensure_tinycnn_model():
    """Download the tiny (92KB) int8 TFLite ASL classifier once."""

    if os.path.exists(TINYCNN_MODEL_PATH):
        return

    os.makedirs(os.path.dirname(TINYCNN_MODEL_PATH), exist_ok=True)

    urllib.request.urlretrieve(TINYCNN_MODEL_URL, TINYCNN_MODEL_PATH)


LANDMARK_MODEL_PATH = "models/asl_landmark_mlp.joblib"
LANDMARK_MODEL_URL = (
    "https://raw.githubusercontent.com/Muhammed-Shehab/asl-fingerspelling/"
    "a59b20f9c88dfaf060724f8400f99836f75540ca/models/letter_model.joblib"
)


def ensure_landmark_model():
    """Download the ~450KB landmark-geometry MLP classifier once."""

    if os.path.exists(LANDMARK_MODEL_PATH):
        return

    os.makedirs(os.path.dirname(LANDMARK_MODEL_PATH), exist_ok=True)

    urllib.request.urlretrieve(LANDMARK_MODEL_URL, LANDMARK_MODEL_PATH)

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

RESNET_CLASSES = (
    [chr(i) for i in range(ord("A"), ord("Z") + 1)]
    + ["del", "nothing", "space"]
)

# Original small CNN architecture (0-9 + A-Z) - selectable in the sidebar
# so a custom-trained .pt file matching this shape can be tried without
# touching any code.
CUSTOMCNN_CLASSES = (
    [str(i) for i in range(10)]
    + [chr(i) for i in range(ord("A"), ord("Z") + 1)]
)

# Heavier, more accurate option: SigLIP2-base fine-tuned on several
# combined ASL alphabet datasets. ~354MB, noticeably slower on CPU
# (measured ~4-5 fps here) - needs a reasonably strong CPU or a GPU.
SIGNBRIDGE_REPO = "Npcalvin/sign-bridge-model"
SIGNBRIDGE_BASE_PROCESSOR = "google/siglip2-base-patch16-224"
SIGNBRIDGE_CLASSES = [chr(i) for i in range(ord("A"), ord("Z") + 1)]

# Tiny, fastest option: int8-quantized TFLite model, 92KB, ~0.2ms/frame.
# Letters only (no space/del), and trained on a single-signer dataset so
# it's more likely to misread an unfamiliar hand/lighting - good for a
# weak laptop, not necessarily the most accurate.
TINYCNN_CLASSES = (
    [chr(i) for i in range(ord("A"), ord("Z") + 1)]
    + ["nothing"]
)


# CLASSIFIER ARCHITECTURES


class ASLResNet(nn.Module):
    """Matches Abuzaid01/asl-sign-language-classifier's model.py exactly,
    since its checkpoint is a plain torchvision ResNet50 state dict, not a
    standard Hugging Face architecture."""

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


class CustomCNN(nn.Module):

    def __init__(self, num_classes):
        super(CustomCNN, self).__init__()

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)

        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc1 = nn.Linear(256, 128)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):

        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)

        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)

        x = torch.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)

        x = torch.relu(self.bn4(self.conv4(x)))

        x = self.global_pool(x)
        x = torch.flatten(x, 1)

        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)

        return self.fc2(x)


# LOAD CLASSIFIERS


@st.cache_resource
def load_resnet50():

    weights_path = hf_hub_download(
        CLASSIFIER_REPO,
        "pytorch_model.bin"
    )

    model = ASLResNet(len(RESNET_CLASSES))
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()

    return model


@st.cache_resource
def load_customcnn_from_bytes(file_bytes):

    import io

    model = CustomCNN(len(CUSTOMCNN_CLASSES))
    model.load_state_dict(
        torch.load(io.BytesIO(file_bytes), map_location=device)
    )
    model.to(device)
    model.eval()

    return model


CUSTOMCNN_WEIGHTS_PATH = "models/custom_cnn.pt"


@st.cache_resource
def load_our_customcnn():

    model = CustomCNN(len(CUSTOMCNN_CLASSES))
    model.load_state_dict(
        torch.load(CUSTOMCNN_WEIGHTS_PATH, map_location=device)
    )
    model.to(device)
    model.eval()

    return model


@st.cache_resource
def load_signbridge():

    processor = AutoImageProcessor.from_pretrained(SIGNBRIDGE_BASE_PROCESSOR)
    model = AutoModelForImageClassification.from_pretrained(SIGNBRIDGE_REPO)
    model.to(device)
    model.eval()

    return model, processor


@st.cache_resource
def load_tinycnn():

    ensure_tinycnn_model()

    interpreter = Interpreter(model_path=TINYCNN_MODEL_PATH)
    interpreter.allocate_tensors()

    return interpreter


@st.cache_resource
def load_landmark_model():

    ensure_landmark_model()

    bundle = joblib.load(LANDMARK_MODEL_PATH)
    model = bundle["model"]
    classes = [str(c) for c in bundle["classes"]]

    return model, classes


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
# Three classifier "kinds" with different inference code:
#   "torch"  - our own nn.Module (ASLResNet / CustomCNN)
#   "hf"     - a Hugging Face transformers model + its own processor
#   "tflite" - the quantized int8 TFLite model

def classify_hand(hand_bgr, classifier, classes, kind="torch"):

    if kind == "tflite":
        return _classify_tflite(hand_bgr, classifier, classes)

    # Both "torch" and "hf" start from the same RGB PIL crop
    hand_rgb = cv2.cvtColor(hand_bgr, cv2.COLOR_BGR2RGB)
    hand_pil = Image.fromarray(hand_rgb)

    if kind == "hf":
        model, processor = classifier
        inputs = processor(images=hand_pil, return_tensors="pt")

        with torch.no_grad():
            logits = model(**inputs).logits

    else:
        model = classifier
        tensor = transform(hand_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)

    probabilities = torch.softmax(logits, dim=1)
    confidence, prediction = torch.max(probabilities, dim=1)

    predicted_class = classes[prediction.item()]
    confidence = confidence.item()

    return predicted_class, confidence


def _classify_tflite(hand_bgr, interpreter, classes):

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    hand_gray = cv2.cvtColor(hand_bgr, cv2.COLOR_BGR2GRAY)
    hand_resized = cv2.resize(hand_gray, (64, 64))

    in_scale, in_zero_point = input_details["quantization"]
    normalized = hand_resized.astype(np.float32) / 255.0
    quantized = np.round(normalized / in_scale + in_zero_point).astype(np.int8)
    quantized = quantized.reshape(1, 64, 64, 1)

    interpreter.set_tensor(input_details["index"], quantized)
    interpreter.invoke()

    raw_output = interpreter.get_tensor(output_details["index"])[0]
    out_scale, out_zero_point = output_details["quantization"]
    logits = (raw_output.astype(np.float32) - out_zero_point) * out_scale

    probabilities = torch.softmax(torch.from_numpy(logits), dim=0)
    confidence, prediction = torch.max(probabilities, dim=0)

    return classes[prediction.item()], confidence.item()


# CLASSIFY FROM HAND GEOMETRY (no cropped image needed)
# Same wrist-centered, scale-normalized landmark features used to train
# Muhammed-Shehab/asl-fingerspelling's MLP - this looks at hand shape
# instead of pixels, so background/lighting/skin tone don't matter.

def classify_from_landmarks(hand_landmarks, model, classes):

    pts = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks],
        dtype=np.float32
    )
    pts -= pts[0]

    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))

    if scale < 1e-6:
        return "Uncertain", 0.0

    pts /= scale
    features = pts.flatten().reshape(1, -1)

    probabilities = model.predict_proba(features)[0]
    prediction = int(np.argmax(probabilities))

    return classes[prediction], float(probabilities[prediction])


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

    # Force the box square (centered) before resizing to a square input
    # later - otherwise a non-square crop gets stretched/squished, which
    # distorts shape-sensitive signs (e.g. the curve in "C").
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) / 2

    x1, x2 = center_x - side, center_x + side
    y1, y2 = center_y - side, center_y + side

    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(width, int(x2))
    y2 = min(height, int(y2))

    return x1, y1, x2, y2


# DETECT HAND(S) AND CLASSIFY

def process_frame(hands_detector, image_bgr, timestamp_ms, classifier, classes, kind="torch", classification_conf=0.5):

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

        if kind == "landmark":
            # No pixels needed - classifies directly from hand geometry.
            label, confidence = classify_from_landmarks(
                hand_landmarks, classifier, classes
            )
        else:
            hand_crop = output_image[y1:y2, x1:x2]

            if hand_crop.size == 0:
                continue

            label, confidence = classify_hand(hand_crop, classifier, classes, kind=kind)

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


# SHARED CLASSIFIER
# (which model + class list recv() uses; swapped from the sidebar without
# touching any code)

class SharedClassifier:

    def __init__(self, classifier, classes, kind):
        self.lock = threading.Lock()
        self.classifier = classifier
        self.classes = classes
        self.kind = kind

    def update(self, classifier, classes, kind):
        with self.lock:
            self.classifier = classifier
            self.classes = classes
            self.kind = kind

    def get(self):
        with self.lock:
            return self.classifier, self.classes, self.kind


if "shared_classifier" not in st.session_state:
    st.session_state.shared_classifier = SharedClassifier(
        load_resnet50(), RESNET_CLASSES, "torch"
    )

shared_classifier = st.session_state.shared_classifier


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


# SHARED STATUS
# (live "is a hand visible right now" + hold progress, for the badge in
# the UI - separate from the transcript itself)

class SharedStatus:

    def __init__(self):
        self.lock = threading.Lock()
        self.hand_present = False
        self.progress_text = ""

    def update(self, hand_present, progress_text):
        with self.lock:
            self.hand_present = hand_present
            self.progress_text = progress_text

    def get(self):
        with self.lock:
            return self.hand_present, self.progress_text


if "shared_status" not in st.session_state:
    st.session_state.shared_status = SharedStatus()

shared_status = st.session_state.shared_status

# How many of the last SIGN_HOLD_FRAMES frames must agree before a letter
# is "locked in" to the transcript. Using a majority rather than requiring
# every single frame to agree means one flickered/low-confidence frame
# (normal webcam noise) doesn't throw away all progress.
SIGN_HOLD_FRAMES = 10
SIGN_HOLD_AGREEMENT = 6

# How many consecutive frames with no clear sign before the lock on the
# last committed letter is released (so holding the same letter twice in
# a row needs a brief pause, but a single missed frame doesn't count as
# "hand left the frame").
HAND_ABSENT_RESET = 5


@st.cache_resource
def get_rtc_configuration():
    """A fresh RTCConfiguration object on every script rerun looks like a
    "changed" config to streamlit-webrtc, which can trigger an unnecessary
    WebRTC renegotiation - visible as the camera feed refreshing on every
    click/slider move. Caching it keeps the same object across reruns."""

    return RTCConfiguration(
        {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
    )


def build_hand_landmarker(detection_conf):

    # MediaPipe has three separate thresholds - tying all of them to the
    # one sidebar slider means lowering it actually helps on a weaker/
    # darker camera, instead of only loosening one of three gates.
    options = mp_vision.HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=HAND_LANDMARKER_MODEL_PATH
        ),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=detection_conf,
        min_hand_presence_confidence=detection_conf,
        min_tracking_confidence=detection_conf
    )

    return mp_vision.HandLandmarker.create_from_options(options)


class ASLVideoProcessor(VideoProcessorBase):

    def __init__(self):
        self.start_time = time.monotonic()
        self.detection_conf = None
        self.hands_detector = None
        self.last_timestamp_ms = -1

        # Letter-hold state: a sign only reaches the transcript once it has
        # been read the same way for SIGN_HOLD_AGREEMENT out of the last
        # SIGN_HOLD_FRAMES frames. The lock then blocks that same letter
        # from repeating until the hand is dropped and shown again, so
        # holding one sign doesn't spam the transcript.
        self.buffer = deque(maxlen=SIGN_HOLD_FRAMES)
        self.locked_label = None
        self.absent_streak = 0
        self.progress_text = ""

    def recv(self, frame):

        image_bgr = frame.to_ndarray(format="bgr24")

        detection_conf, classification_conf = shared_settings.get()

        # The Tasks API bakes the confidence into the detector at creation
        # time, so rebuild it only when the slider actually changes.
        if detection_conf != self.detection_conf:
            self.detection_conf = detection_conf
            if self.hands_detector is not None:
                self.hands_detector.close()
            self.hands_detector = build_hand_landmarker(detection_conf)

        # detect_for_video requires a strictly increasing timestamp. Two
        # frames landing in the same millisecond (easy on a fast machine)
        # would otherwise throw inside MediaPipe and freeze the feed, so
        # clamp to always be at least 1ms past the last one we sent.
        timestamp_ms = max(
            int((time.monotonic() - self.start_time) * 1000),
            self.last_timestamp_ms + 1
        )
        self.last_timestamp_ms = timestamp_ms

        classifier, classes, kind = shared_classifier.get()

        try:
            output_image, predictions = process_frame(
                self.hands_detector,
                image_bgr,
                timestamp_ms,
                classifier,
                classes,
                kind=kind,
                classification_conf=classification_conf
            )
        except Exception:
            # One bad frame (model quirk, odd crop, etc.) shouldn't freeze
            # the whole feed - show the raw frame and keep going instead
            # of letting the exception kill this video track.
            output_image = image_bgr
            predictions = []

        self._update_transcript(predictions)
        shared_status.update(bool(predictions), self.progress_text)

        cv2.putText(
            output_image,
            self.progress_text,
            (10, output_image.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 220, 255),
            2
        )

        return av.VideoFrame.from_ndarray(output_image, format="bgr24")

    def _update_transcript(self, predictions):

        label = predictions[0]["label"] if predictions else None

        if label == "Uncertain":
            label = None

        if label is None:
            self.absent_streak += 1
            # A single missed/low-confidence frame is normal webcam noise
            # and shouldn't wipe hold progress. Only release the lock on
            # the last committed letter after a real, sustained gap.
            if self.absent_streak >= HAND_ABSENT_RESET:
                self.locked_label = None
            self.buffer.append(None)
        else:
            self.absent_streak = 0
            self.buffer.append(label)

        seen = [l for l in self.buffer if l is not None]

        if not seen:
            self.progress_text = ""
            return

        most_common, count = Counter(seen).most_common(1)[0]
        self.progress_text = f"Holding '{most_common}': {count}/{SIGN_HOLD_AGREEMENT}"

        if count >= SIGN_HOLD_AGREEMENT and most_common != self.locked_label:

            if most_common == "space":
                shared_transcript.add_space()
            elif most_common == "del":
                shared_transcript.backspace()
            else:
                shared_transcript.append_letter(most_common)

            self.locked_label = most_common
            self.buffer.clear()
            self.progress_text = f"Locked in: {most_common}"


# STREAMLIT UI

st.title(
    "ASL Detection and Classification"
)

st.write(
    "Live webcam feed. MediaPipe Hands detects the hand in real time, "
    "the chosen classifier reads the fingerspelled letter, and each sign "
    "is held briefly before it's added to the transcript — so you spell "
    "out whole words, not just single signs."
)

with st.expander("Don't know a sign? Click here"):
    st.image("docs/ASL signs.png", use_container_width=True)


# SIDEBAR CONTROLS

st.sidebar.header("Detection settings")

detection_conf = st.sidebar.slider(
    "Hand detection confidence (MediaPipe)",
    min_value=0.05,
    max_value=0.9,
    value=0.5,
    step=0.05,
    help="If the hand isn't being detected at all on this device/camera, "
         "try lowering this."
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


# CLASSIFIER CHOICE
# Pick based on what the machine running this can handle - heavier
# models are more accurate but need more CPU/RAM.

st.sidebar.header("Classifier")

classifier_choice = st.sidebar.radio(
    "Model",
    [
        "Landmark MLP (450KB, geometry-based - ignores background)",
        "Ultra-light - TinyCNN (92KB, fastest, letters only)",
        "Light - ResNet50 (~100MB, default)",
        "Heavy - SigLIP2 (~354MB, most accurate, needs a strong CPU/GPU)",
        "Our Custom CNN (0-9 + A-Z, trained in notebooks/)",
        "Upload custom CNN (.pt)",
    ],
    index=2
)

if classifier_choice.startswith("Landmark MLP"):
    with st.spinner("Loading classifier..."):
        active_classifier, active_classes = load_landmark_model()
    active_kind = "landmark"

elif classifier_choice.startswith("Ultra-light"):
    with st.spinner("Loading classifier..."):
        active_classifier = load_tinycnn()
    active_classes = TINYCNN_CLASSES
    active_kind = "tflite"

elif classifier_choice.startswith("Heavy"):
    with st.spinner("Downloading/loading SigLIP2 (~354MB, first time only)..."):
        active_classifier = load_signbridge()
    active_classes = SIGNBRIDGE_CLASSES
    active_kind = "hf"

elif classifier_choice.startswith("Our Custom CNN"):
    active_classifier = load_our_customcnn()
    active_classes = CUSTOMCNN_CLASSES
    active_kind = "torch"

elif classifier_choice == "Upload custom CNN (.pt)":

    uploaded_weights = st.sidebar.file_uploader(
        "Custom CNN weights",
        type=["pt", "pth"],
        help="Must match the CustomCNN architecture (0-9 + A-Z, 36 classes)."
    )

    if uploaded_weights is not None:
        active_classifier = load_customcnn_from_bytes(uploaded_weights.getvalue())
        active_classes = CUSTOMCNN_CLASSES
    else:
        st.sidebar.warning("Upload a .pt file - using the default ResNet50 until then.")
        active_classifier = load_resnet50()
        active_classes = RESNET_CLASSES
    active_kind = "torch"

else:
    active_classifier = load_resnet50()
    active_classes = RESNET_CLASSES
    active_kind = "torch"

shared_classifier.update(active_classifier, active_classes, active_kind)


# MAIN LAYOUT: webcam on the left, transcript + stats on the right

col_video, col_transcript = st.columns([3, 2])

with col_video:
    st.header("Live Webcam")

    webrtc_ctx = webrtc_streamer(
        key="asl-detection",
        video_processor_factory=ASLVideoProcessor,
        rtc_configuration=get_rtc_configuration(),
        media_stream_constraints={"video": True, "audio": False},
    )

    status_placeholder = st.empty()

with col_transcript:
    st.header("Transcript")

    stat_cols = st.columns(3)
    letters_metric = stat_cols[0].empty()
    words_metric = stat_cols[1].empty()
    time_metric = stat_cols[2].empty()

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

    speak_live = st.checkbox("🔊 Speak each letter as it's signed", value=False)

    speak_component = st.empty()


def render_transcript_card(text):

    safe_text = html.escape(text) if text else (
        "<span style='opacity:0.5'>Nothing signed yet…</span>"
    )

    return f"""
    <div style="background:#1e293b;border:1px solid #334155;border-radius:12px;
                padding:24px;min-height:120px;font-family:'Courier New',monospace;
                font-size:28px;color:#e2e8f0;letter-spacing:1px;word-wrap:break-word;">
        {safe_text}
    </div>
    """


def render_status(hand_present, progress_text):

    if hand_present:
        return f"🟢 {progress_text or 'Hand detected'}"

    return "⚪ No hand detected"


if "session_start" not in st.session_state:
    st.session_state.session_start = time.time()

if "spoken_length" not in st.session_state:
    st.session_state.spoken_length = 0


def render_stats(text):

    elapsed = int(time.time() - st.session_state.session_start)
    minutes, seconds = divmod(elapsed, 60)

    letters = sum(1 for c in text if c != " ")
    words = len(text.split())

    return letters, words, f"{minutes:02d}:{seconds:02d}"


def speak_new_letters(text):
    """Speak only what's been added since the last check, so each sign
    gets read out loud as soon as it locks in - not the whole transcript
    repeated every time."""

    spoken_length = st.session_state.spoken_length

    if len(text) < spoken_length:
        # Backspace/clear happened - just resync, nothing to speak.
        st.session_state.spoken_length = len(text)
        return

    new_text = text[spoken_length:]
    st.session_state.spoken_length = len(text)

    if not new_text.strip():
        return

    with speak_component.container():
        components.html(
            f"""
            <script>
            const utterance = new SpeechSynthesisUtterance({json.dumps(new_text)});
            window.speechSynthesis.speak(utterance);
            </script>
            """,
            height=0
        )


def refresh_ui():

    text = shared_transcript.get()
    hand_present, progress_text = shared_status.get()
    letters, words, session_time = render_stats(text)

    transcript_placeholder.markdown(
        render_transcript_card(text), unsafe_allow_html=True
    )
    letters_metric.metric("Letters", letters)
    words_metric.metric("Words", words)
    time_metric.metric("Session", session_time)
    status_placeholder.markdown(render_status(hand_present, progress_text))

    if speak_live:
        speak_new_letters(text)
    else:
        # Keep in sync so toggling it back on doesn't dump everything
        # signed while it was off all at once.
        st.session_state.spoken_length = len(text)


refresh_ui()

# Keep the UI live while the stream is running: webrtc_streamer processes
# frames on its own background thread, so the main script needs to keep
# polling the shared state and redraw it.
if webrtc_ctx.state.playing:
    while webrtc_ctx.state.playing:
        refresh_ui()
        time.sleep(0.3)
