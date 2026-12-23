import numpy as np
import streamlit as st
from matplotlib.figure import Figure

from utils.preprocessing import decode_image, process_ecg_image, VECTOR_SIZE
from utils.prediction import load_ecg_model, predict, CLASS_NAMES

st.set_page_config(page_title="ECG AI Application", page_icon="🫀", layout="wide")


@st.cache_resource
def get_model():
    return load_ecg_model()


def plot_signal(res):
    height = res["height"]
    fig = Figure(figsize=(12, 3.2))
    ax = fig.subplots()
    ax.plot(height, linewidth=0.8, color="blue")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.5)
    ax.scatter(res["max_idx"], height[res["max_idx"]], color="red", s=18,
               label=f"Maxima ({len(res['max_idx'])})")
    ax.scatter(res["min_idx"], height[res["min_idx"]], color="green", s=18,
               label=f"Minima ({len(res['min_idx'])})")
    ax.set_title(f"Height signal ({len(height)} points)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_features(vec):
    fig = Figure(figsize=(12, 2.6))
    ax = fig.subplots()
    ax.plot(vec, marker="o", markersize=3, linewidth=0.8, color="purple")
    ax.set_title(f"Feature vector (length={VECTOR_SIZE}, non-zero={np.count_nonzero(vec)})")
    fig.tight_layout()
    return fig


# Sidebar
with st.sidebar:
    try:
        st.image("assets/logo.png", use_container_width=True)
    except Exception:
        pass
    st.header("About")
    st.write(
        "Lightweight ECG classification from Lead II turning-point features "
        "using a 1D CNN."
    )
    st.caption("Classes: Normal, Abnormal Heartbeat, Myocardial Infarction")
    st.warning(
        "Experimental research tool. Output is not a clinical diagnosis "
        "and must not be used for medical decisions."
    )

# Main
st.title("ECG AI Application")
st.write("Upload a 12-lead ECG image (pink grid, Lead II rhythm strip at the bottom).")

uploaded = st.file_uploader("ECG image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    img = decode_image(uploaded.getvalue())

    with st.spinner("Processing ECG image..."):
        res, err = process_ecg_image(img)

    col_a, col_b = st.columns(2)
    if img is not None:
        col_a.subheader("Uploaded image")
        col_a.image(img, channels="BGR", use_container_width=True)

    if err:
        st.error(err)
        st.stop()

    col_b.subheader("Extracted Lead II strip")
    col_b.image(res["strip"], channels="BGR", use_container_width=True)

    try:
        model = get_model()
    except Exception as e:
        st.error(f"Could not load the model: {e}")
        st.stop()

    probs, idx = predict(model, res["feature_vec"])

    st.divider()
    st.subheader("Result")
    c1, c2 = st.columns([1, 2])
    c1.metric("Predicted class", CLASS_NAMES[idx])
    c1.metric("Confidence", f"{probs[idx] * 100:.1f}%")
    if probs[idx] < 0.60:
        c1.info("Low confidence. Treat this result with extra caution.")
    if res["n_turning_points"] > VECTOR_SIZE:
        c1.caption(
            f"{res['n_turning_points']} turning points found; "
            f"first {VECTOR_SIZE} used (same as training)."
        )

    c2.write("Class probabilities")
    c2.bar_chart({name: float(p) for name, p in zip(CLASS_NAMES, probs)})

    st.divider()
    with st.expander("Signal details", expanded=True):
        st.pyplot(plot_signal(res))
        st.pyplot(plot_features(res["feature_vec"]))
    with st.expander("Binarized strip"):
        st.image(res["binary"], use_container_width=True)