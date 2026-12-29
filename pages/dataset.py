from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model_utils import short_label
from ui_common import CLASS_CHART_PATH, EXAMPLE_PHOTO_PATH, RESULTS_DIR, model_metadata


st.markdown('<div class="section-label">DATA EXPLORER</div>', unsafe_allow_html=True)
st.title("Know the data behind the prediction")
st.write("The training notebook audits one local PlantVillage copy, removes exact duplicates, and splits images before augmentation.")

counts_path = RESULTS_DIR / "class_counts.csv"
if model_metadata().get("quick_smoke_mode"):
    counts = pd.DataFrame()
elif counts_path.is_file():
    try:
        counts = pd.read_csv(counts_path)
    except (OSError, pd.errors.ParserError):
        counts = pd.DataFrame()
else:
    counts = pd.DataFrame()

if counts.empty or not {"class", "images"}.issubset(counts.columns):
    counts = pd.DataFrame(
        [
            ("Pepper__bell___Bacterial_spot", 997),
            ("Pepper__bell___healthy", 1478),
            ("Potato___Early_blight", 1000),
            ("Potato___healthy", 152),
            ("Potato___Late_blight", 1000),
            ("Tomato__Target_Spot", 1404),
            ("Tomato__Tomato_mosaic_virus", 373),
            ("Tomato__Tomato_YellowLeaf__Curl_Virus", 3208),
            ("Tomato_Bacterial_spot", 2127),
            ("Tomato_Early_blight", 1000),
            ("Tomato_healthy", 1585),
            ("Tomato_Late_blight", 1901),
            ("Tomato_Leaf_Mold", 952),
            ("Tomato_Septoria_leaf_spot", 1771),
            ("Tomato_Spider_mites_Two_spotted_spider_mite", 1676),
        ],
        columns=["class", "images"],
    )

total = int(counts["images"].sum())
smallest = counts.loc[counts["images"].idxmin()]
largest = counts.loc[counts["images"].idxmax()]
metric_columns = st.columns(4)
metric_columns[0].metric("Supported classes", f"{len(counts):,}")
metric_columns[1].metric("Unique usable images", f"{total:,}")
metric_columns[2].metric("Smallest class", f"{int(smallest['images']):,}", "Potato healthy")
metric_columns[3].metric("Largest class", f"{int(largest['images']):,}", "Tomato yellow leaf curl")

left, right = st.columns([1.05, 0.95], gap="large")
with left:
    st.subheader("Images by class")
    chart_data = counts.sort_values("images").copy()
    labels = chart_data["class"].map(lambda value: short_label(str(value), limit=36))
    figure, axis = plt.subplots(figsize=(9, 6.4))
    bars = axis.barh(labels, chart_data["images"], color="#287a57", height=0.7)
    axis.bar_label(bars, fmt="{:,.0f}", padding=4, fontsize=8)
    axis.set_xlabel("Unique usable images")
    axis.set_title("Audited class coverage")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.grid(axis="x", alpha=0.18)
    axis.set_axisbelow(True)
    axis.tick_params(axis="y", labelsize=8, length=0)
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)
with right:
    st.subheader("Example training image")
    if EXAMPLE_PHOTO_PATH.is_file():
        st.image(EXAMPLE_PHOTO_PATH, caption="Labeled example · Tomato late blight", width="stretch")
    st.markdown(
        "The model learns from close-up PlantVillage leaf images. Field photos can differ in background, "
        "lighting, camera focus, and symptom stage."
    )

st.subheader("What the audit found")
st.markdown(
    "- One copy contains **20,638 supported image files**.\n"
    "- The audit decoded every file, found **14 exact duplicates**, and retained **20,624 unique images**.\n"
    "- No unreadable images or exact duplicates with conflicting labels were found.\n"
    "- The duplicate nested dataset tree is not mixed into the split.\n"
    "- The brief describes about **38 classes / 54,000 images**; this supplied workspace currently provides **15 classes**."
)
st.info("The test set is stratified and held out before training augmentation. Class balancing is applied only to training batches.")
if CLASS_CHART_PATH.is_file():
    with st.expander("View the exported dataset chart"):
        st.image(CLASS_CHART_PATH, width="stretch")
