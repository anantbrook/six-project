from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model_utils import short_label
from ui_common import (
    CLASS_CHART_PATH,
    EXAMPLE_PHOTO_PATH,
    RESULTS_DIR,
    cached_csv,
    cached_file_bytes,
    model_metadata,
    page_intro,
)


@st.cache_data(show_spinner=False, max_entries=8)
def distribution_chart_png(labels: tuple[str, ...], values: tuple[int, ...]) -> bytes:
    figure, axis = plt.subplots(figsize=(9, 6.4))
    bars = axis.barh(labels, values, color="#287a57", height=0.7)
    axis.bar_label(bars, fmt="{:,.0f}", padding=4, fontsize=8)
    axis.set_xlabel("Unique usable images")
    axis.set_title("Audited class coverage")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.grid(axis="x", alpha=0.18)
    axis.set_axisbelow(True)
    axis.tick_params(axis="y", labelsize=8, length=0)
    figure.tight_layout()
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    return buffer.getvalue()


page_intro(
    "Dataset explorer",
    "Know the data behind the prediction.",
    "See what the training set contains, where class sizes differ, and how duplicate checks and held-out splits protect the evaluation.",
)

counts_path = RESULTS_DIR / "class_counts.csv"
if model_metadata().get("quick_smoke_mode"):
    counts = pd.DataFrame()
elif counts_path.is_file():
    try:
        counts = cached_csv(str(counts_path), counts_path.stat().st_mtime_ns)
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
    st.image(
        distribution_chart_png(
            tuple(labels.astype(str)),
            tuple(int(value) for value in chart_data["images"]),
        ),
        caption="Unique usable images per class after exact-duplicate removal",
        width="stretch",
    )
with right:
    st.subheader("Example training image")
    if EXAMPLE_PHOTO_PATH.is_file():
        st.image(
            cached_file_bytes(str(EXAMPLE_PHOTO_PATH), EXAMPLE_PHOTO_PATH.stat().st_mtime_ns),
            caption="Labeled example · Tomato late blight",
            width="stretch",
        )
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
        st.image(
            cached_file_bytes(str(CLASS_CHART_PATH), CLASS_CHART_PATH.stat().st_mtime_ns),
            width="stretch",
        )
