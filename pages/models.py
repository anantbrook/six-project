from __future__ import annotations

from io import BytesIO

import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ui_common import (
    MODEL_METRICS_PATH,
    RESULTS_DIR,
    cached_csv,
    cached_file_bytes,
    model_metadata,
    page_intro,
)


@st.cache_data(show_spinner=False, max_entries=8)
def score_chart_png(model_names: tuple[str, ...], score_values: tuple[tuple[float, ...], ...]) -> bytes:
    figure, axis = plt.subplots(figsize=(10, 4.2))
    chart = pd.DataFrame(
        score_values,
        index=model_names,
        columns=("accuracy", "macro_precision", "macro_recall", "macro_f1"),
    )
    chart.plot.bar(ax=axis, ylim=(0, 1), width=0.78)
    axis.set_ylabel("Test score")
    axis.set_title("Held-out test metrics")
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    axis.tick_params(axis="x", rotation=12)
    figure.tight_layout()
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    return buffer.getvalue()


page_intro(
    "Benchmark studio",
    "Compare the models with context.",
    "Review held-out test scores, training time, and single-image latency together, then inspect where each model succeeds or struggles.",
)

metadata = model_metadata()
if metadata.get("quick_smoke_mode"):
    st.warning(
        "Smoke-test results use a tiny balanced sample and random initial weights. They validate the pipeline only; "
        "do not interpret these scores as model quality."
    )

if not MODEL_METRICS_PATH.is_file():
    st.info("No model comparison has been exported yet. Run the notebook or start training with `run_project.bat`.")
    st.stop()

try:
    metrics = cached_csv(str(MODEL_METRICS_PATH), MODEL_METRICS_PATH.stat().st_mtime_ns)
except (OSError, pd.errors.ParserError) as exc:
    st.error(f"The model comparison file could not be read: {exc}")
    st.stop()

required = {"model", "accuracy", "macro_precision", "macro_recall", "macro_f1"}
if not required.issubset(metrics.columns):
    st.error("The metrics file is missing one or more required classification scores.")
    st.stop()
if metrics.empty:
    st.info("The metrics file is empty. Run model evaluation again.")
    st.stop()

score_columns = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
best = metrics.sort_values("macro_f1", ascending=False).iloc[0]
score, model_name, latency = st.columns(3)
score.metric("Best macro F1", f"{best['macro_f1']:.3f}")
model_name.metric("Leading model", str(best["model"]))
if "single_image_latency_ms" in metrics.columns:
    latency.metric("Its measured latency", f"{best['single_image_latency_ms']:.0f} ms")
else:
    latency.metric("Its measured latency", "Not recorded")

st.subheader("Held-out test scores")
st.caption("Macro precision, recall, and F1 give each class equal weight. The 90% figure is a target, not a promised result.")
chart_rows = tuple(
    tuple(float(value) for value in row)
    for row in metrics[score_columns].itertuples(index=False, name=None)
)
st.image(
    score_chart_png(tuple(metrics["model"].astype(str)), chart_rows),
    caption="Accuracy and macro-averaged scores on the held-out test split",
    width="stretch",
)
display_columns = [column for column in (
    "model", "accuracy", "macro_precision", "macro_recall", "macro_f1", "train_seconds", "single_image_latency_ms"
) if column in metrics.columns]
st.dataframe(
    metrics[display_columns].sort_values("macro_f1", ascending=False),
    hide_index=True,
    width="stretch",
    column_config={
        "accuracy": st.column_config.NumberColumn(format="%.3f"),
        "macro_precision": st.column_config.NumberColumn(format="%.3f"),
        "macro_recall": st.column_config.NumberColumn(format="%.3f"),
        "macro_f1": st.column_config.NumberColumn(format="%.3f"),
        "train_seconds": st.column_config.NumberColumn(format="%.1f s"),
        "single_image_latency_ms": st.column_config.NumberColumn(format="%.1f ms"),
    },
)

st.divider()
selected = st.selectbox("Inspect per-model evidence", metrics["model"].astype(str).tolist())
confusion_path = RESULTS_DIR / f"confusion_matrix_{selected}.png"
report_path = RESULTS_DIR / f"per_class_report_{selected}.csv"
curves_path = RESULTS_DIR / "training_curves.png"
left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader("Confusion matrix")
    if confusion_path.is_file():
        st.image(
            cached_file_bytes(str(confusion_path), confusion_path.stat().st_mtime_ns),
            width="stretch",
        )
    else:
        st.info("This model’s confusion matrix has not been exported.")
with right:
    st.subheader("Per-class report")
    if report_path.is_file():
        st.dataframe(
            cached_csv(str(report_path), report_path.stat().st_mtime_ns, index_col=0),
            height=440,
            width="stretch",
        )
    else:
        st.info("This model’s per-class report has not been exported.")

st.subheader("Training history")
if metadata.get("quick_smoke_mode"):
    st.info("The smoke run checks that training and export execute. Its one-epoch or missing history is omitted here because it cannot show a useful learning trend.")
elif curves_path.is_file():
    st.image(
        cached_file_bytes(str(curves_path), curves_path.stat().st_mtime_ns),
        caption="Training and validation loss and accuracy",
        width="stretch",
    )
else:
    st.info("Training curves appear after evaluation finishes.")
