from __future__ import annotations

from io import BytesIO
import time
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from model_utils import predict_batch, short_label
from ui_common import (
    EXAMPLE_PHOTO_PATH,
    LABEL_PATH,
    LOW_CONFIDENCE,
    MAX_UPLOAD_BYTES,
    MODEL_PATH,
    care_note,
    load_artifacts,
    readable_label,
)


st.markdown(
    """
    <section class="hero">
      <div class="eyebrow">Computer vision for crop care</div>
      <h1>See what your leaf may be telling you.</h1>
    <p>Upload a photo or use your camera to review likely classes and confidence from a compact LiteRT model.</p>
    </section>
    """,
    unsafe_allow_html=True,
)
st.markdown('<div class="section-label">IMAGE CHECK</div>', unsafe_allow_html=True)
st.subheader("Start with a clear leaf photo")
st.write("Use a sharp, well-lit image with one leaf filling most of the frame.")

if not MODEL_PATH.is_file() or not LABEL_PATH.is_file():
    st.warning("The trained model is not ready yet.")
    st.markdown(
        "Run `run_project.bat --fast` to train MobileNetV2, or open the notebook and run its training and export cells. "
        "The app uses the saved model and class mapping from the project’s `models` folder."
    )
    st.stop()

try:
    model, class_names, tf = load_artifacts(
        str(MODEL_PATH), str(LABEL_PATH), MODEL_PATH.stat().st_mtime
    )
except (OSError, ValueError, RuntimeError) as exc:
    st.error(f"The saved model could not be loaded: {exc}")
    st.stop()

file_photo = st.file_uploader(
    "Choose a leaf image", type=["jpg", "jpeg", "png"], help="JPG or PNG · up to 15 MB"
)
camera_photo = st.camera_input("Or take a leaf photo", key="leaf_camera")
use_example = st.checkbox("Use the labeled example photo", value=False, disabled=not EXAMPLE_PHOTO_PATH.is_file())
source = camera_photo or file_photo
if use_example and source is None:
    source = EXAMPLE_PHOTO_PATH

if source is None:
    st.info("Your image stays in this app session and is used only for this prediction.")
    st.stop()

if hasattr(source, "size") and source.size > MAX_UPLOAD_BYTES:
    st.error("This image is larger than 15 MB. Choose a smaller image and try again.")
    st.stop()

try:
    image_source = source if isinstance(source, (str, Path)) else BytesIO(source.getvalue())
    image = ImageOps.exif_transpose(Image.open(image_source)).convert("RGB")
    image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    resized = image.resize((224, 224), Image.Resampling.BILINEAR)
    batch = np.asarray(resized, dtype=np.float32)[None, ...]
except (OSError, ValueError) as exc:
    st.error(f"This image could not be opened. Choose a valid JPG, JPEG, or PNG file. Details: {exc}")
    st.stop()

with st.spinner("Checking the leaf photo…"):
    started = time.perf_counter()
    try:
        scores = predict_batch(model, batch)[0]
    except (ValueError, RuntimeError, OSError) as exc:
        st.error(f"The model could not process this image: {exc}")
        st.stop()
    elapsed_ms = (time.perf_counter() - started) * 1000
    order = np.argsort(scores)[::-1][: min(3, len(class_names))]

top_index = int(order[0])
confidence = float(scores[top_index])

st.divider()
left, right = st.columns([0.9, 1.1], gap="large")
with left:
    st.image(image, caption="Checked leaf", width="stretch")
with right:
    st.markdown('<div class="section-label">MOST LIKELY CLASS</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="result-card"><div class="result-name">{readable_label(class_names[top_index])}</div>'
        f'<div class="small-copy">Model confidence · {confidence:.1%}</div></div>',
        unsafe_allow_html=True,
    )
    st.progress(min(max(confidence, 0.0), 1.0), text="Prediction confidence")
    if confidence < LOW_CONFIDENCE:
        st.warning("The model is uncertain. Try a sharper photo with one leaf clearly visible.")
    st.info(care_note(class_names[top_index]))

st.markdown("#### Other likely classes")
columns = st.columns(len(order))
for column, index in zip(columns, order):
    with column:
        st.metric(short_label(class_names[int(index)]), f"{float(scores[index]):.1%}")

st.caption("This compact hosted model returns class probabilities. It does not produce an attention map.")

st.caption(f"Inference time: {elapsed_ms:.0f} ms · Classes available: {len(class_names)}")
st.caption("PlantVillage photos are the training source. Field lighting, camera quality, or symptoms outside the dataset can change results.")
