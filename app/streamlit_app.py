# What this file does: a Streamlit web page where a user uploads one fundus
# image and sees a predicted screening category and confidence score.
# What it reads: the trained model via app/inference.py, an optional metrics
# CSV for the sidebar, and the uploaded image bytes.
# What it writes: nothing (uploaded images are never saved to disk).
# Why it exists: gives a simple visual demo of the classifier for the project
# presentation without requiring command-line knowledge.

import pandas as pd
import streamlit as st

from app.inference import (
    load_trained_model,
    preprocess_upload,
    predict_probabilities,
    MODEL_RUN_NAME,
    DISPLAY_NAMES,
)
from config import CLASS_NAMES, FIGURES_DIR

# Confidence below this value triggers a low-confidence warning.
# This threshold is only a rough cut-off; the model's softmax probabilities
# have not been calibrated against a held-out set, so this number should not
# be treated as a precise decision boundary.
LOW_CONFIDENCE = 0.70

# ---------------------------------------------------------------------------
# Page configuration - must be the very first Streamlit call.
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Retinal Screening Assistant",
    page_icon=":eye:",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Heading and introduction.
# ---------------------------------------------------------------------------
st.title("Retinal Screening Assistant")
st.markdown(
    "Upload a colour fundus photograph and the system will return a "
    "screening result for three categories: **Healthy**, **Myopia** and "
    "**Retinitis Pigmentosa**."
)

# Always-visible disclaimer. Using st.warning so it stands out.
st.warning(
    "Student research prototype. This is a screening aid, not a diagnosis. "
    "It knows only three categories (Healthy, Myopia, Retinitis Pigmentosa). "
    "It cannot tell whether an image is a fundus photograph or shows another "
    "disease. A specialist must review every case."
)

# ---------------------------------------------------------------------------
# Sidebar: model info and test accuracy.
# ---------------------------------------------------------------------------
st.sidebar.header("Model information")
st.sidebar.markdown(f"**Backbone:** ResNet50V2")
st.sidebar.markdown(f"**Run name:** {MODEL_RUN_NAME}")

# Try to read the test accuracy from the metrics file. If the file or the
# 'overall' row does not exist, show nothing rather than crashing.
metrics_path = FIGURES_DIR / f"{MODEL_RUN_NAME}_test_metrics.csv"
if metrics_path.exists():
    try:
        metrics_df = pd.read_csv(metrics_path)
        overall = metrics_df[metrics_df["row"] == "overall"]
        if not overall.empty:
            test_acc = float(overall["accuracy"].values[0])
            st.sidebar.markdown(f"**Test accuracy:** {test_acc:.1%}")
    except Exception:
        pass   # If anything goes wrong, stay silent; the page still works.

# ---------------------------------------------------------------------------
# Load model once and cache it so it is not reloaded on every interaction.
# st.cache_resource keeps the object alive across Streamlit re-runs.
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model():
    return load_trained_model()

model = get_model()

# ---------------------------------------------------------------------------
# File uploader.
# ---------------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Choose a fundus image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    # Show the uploaded image so the user can confirm it is the right file.
    st.image(uploaded_file, caption="Uploaded image", use_container_width=True)

    # Run preprocessing and prediction inside a spinner so the user knows
    # the app is working.
    with st.spinner("Analysing image..."):
        file_bytes = uploaded_file.read()
        try:
            image_array = preprocess_upload(file_bytes)
        except ValueError as e:
            st.error(str(e))
            st.stop()

        probs = predict_probabilities(model, image_array)

    # Find the class with the highest probability.
    top_idx = int(probs.argmax())
    top_class = CLASS_NAMES[top_idx]
    top_display = DISPLAY_NAMES[top_class]
    top_prob = float(probs[top_idx])

    # Show the screening result. We deliberately avoid the word "diagnosis".
    st.markdown("---")
    st.subheader("Screening result")
    st.markdown(f"**Predicted category:** {top_display}")
    st.markdown(f"**Model confidence:** {top_prob:.0%}")

    # Bar chart of all three probabilities.
    chart_data = pd.DataFrame(
        {"Probability": probs},
        index=[DISPLAY_NAMES[c] for c in CLASS_NAMES],
    )
    st.bar_chart(chart_data)

    # Low-confidence warning.
    if top_prob < LOW_CONFIDENCE:
        st.info(
            "Low confidence. Please refer this image for specialist review."
        )
