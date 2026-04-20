import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
import os

# =========================
# CONFIG
# =========================
IMG_SIZE = 128
MAX_FRAMES = 30

MODEL_PATH = "fast_model_final.keras"

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# =========================
# LOAD FEATURE EXTRACTOR
# =========================
@st.cache_resource
def load_feature_extractor():
    from tensorflow.keras.applications import MobileNetV2

    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    base_model.trainable = False

    return tf.keras.Model(
        inputs=base_model.input,
        outputs=base_model.output
    )

feature_extractor = load_feature_extractor()

# =========================
# LABEL MAP (EDIT THIS)
# =========================
label_map = {
    0: "Class_1",
    1: "Class_2",
    2: "Class_3"
}

# =========================
# UI
# =========================
st.title("🎥 Video Classification App")
st.write("Upload a video and get prediction")

uploaded_file = st.file_uploader("Upload Video", type=["mp4", "avi", "mov"])

# =========================
# FRAME EXTRACTION
# =========================
def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []

    while len(frames) < MAX_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        frames.append(frame)

    cap.release()

    # padding
    while len(frames) < MAX_FRAMES:
        frames.append(np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8))

    return np.array(frames)

# =========================
# FEATURE EXTRACTION
# =========================
def get_features(frames):
    frames = frames.astype(np.float32) / 255.0

    feats = feature_extractor.predict(frames, verbose=0)
    feats = feats.mean(axis=(1, 2))

    norm = np.linalg.norm(feats, axis=1, keepdims=True)
    feats = feats / (norm + 1e-8)

    return np.expand_dims(feats, axis=0)

# =========================
# PREDICTION
# =========================
if uploaded_file is not None:
    temp_path = "temp_video.mp4"

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.read())

    st.video(uploaded_file)

    if st.button("Predict"):
        with st.spinner("Processing video..."):

            frames = extract_frames(temp_path)
            features = get_features(frames)

            pred = model.predict(features)
            pred_class = np.argmax(pred)
            confidence = np.max(pred)

            label = label_map.get(pred_class, f"Class {pred_class}")

        st.success("Prediction complete!")

        st.subheader("Result")
        st.write(f"**Prediction:** {label}")
        st.write(f"**Confidence:** {confidence:.2f}")

    # cleanup
    if os.path.exists(temp_path):
        os.remove(temp_path)