"""
XRD Crystal System Classifier — Streamlit demo app (v1.1, flat-folder edition)

Portfolio project by Amba Prasad.
UT Austin McCombs — Post Graduate Program in AI & Machine Learning.

Everything lives in ONE folder — no subdirectories. Simpler for both local
development and Streamlit Cloud deployment.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="XRD Crystal Classifier",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# CONSTANTS
# =============================================================================
MODEL_FILE = "xrd_classifier_v1.pth"
EXAMPLES_FILE = "real_examples.json"

TWO_THETA_MIN = 20.0
TWO_THETA_MAX = 80.0
TWO_THETA_STEP = 0.02
TWO_THETA_AXIS = np.arange(TWO_THETA_MIN, TWO_THETA_MAX, TWO_THETA_STEP)

CLASSES = [
    "cubic", "hexagonal", "monoclinic", "orthorhombic",
    "tetragonal", "triclinic", "trigonal",
]

CLASS_COLORS = {
    "cubic":        "#1f77b4",
    "hexagonal":    "#ff7f0e",
    "monoclinic":   "#2ca02c",
    "orthorhombic": "#d62728",
    "tetragonal":   "#9467bd",
    "triclinic":    "#8c564b",
    "trigonal":     "#e377c2",
}


# =============================================================================
# MODEL
# =============================================================================
class XRDClassifier(nn.Module):
    def __init__(self, n_classes=7):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, 7, padding=3)
        self.conv2 = nn.Conv1d(32, 64, 5, padding=2)
        self.conv3 = nn.Conv1d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool1d(4)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(128, 64)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.gap(x).squeeze(-1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


@st.cache_resource
def load_model():
    model = XRDClassifier(n_classes=7)
    try:
        state = torch.load(MODEL_FILE, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        return model, None
    except FileNotFoundError:
        return None, f"Model file '{MODEL_FILE}' not found. It should be in the same folder as this script."
    except Exception as e:
        return None, f"Model loading error: {e}"


@st.cache_resource
def load_real_examples():
    try:
        with open(EXAMPLES_FILE, "r") as f:
            return json.load(f), None
    except FileNotFoundError:
        return None, f"'{EXAMPLES_FILE}' not found — 'Try an example' mode disabled."
    except Exception as e:
        return None, f"Failed to load examples: {e}"


# =============================================================================
# INFERENCE UTILITIES
# =============================================================================
def resample_to_standard_axis(two_theta_arr, intensity_arr):
    return np.interp(TWO_THETA_AXIS, two_theta_arr, intensity_arr, left=0.0, right=0.0)


def normalize_pattern(intensity):
    mx = intensity.max()
    return intensity / mx if mx > 0 else intensity


def predict(model, pattern_1d):
    x = torch.tensor(pattern_1d.astype(np.float32), dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1).numpy()[0]
    predicted_idx = int(np.argmax(probs))
    predicted_class = CLASSES[predicted_idx]
    probabilities = {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}
    return predicted_class, probabilities


# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    st.markdown("# 🔬 XRD Classifier")
    st.markdown("### About")
    st.markdown("""
A **1D-CNN** that identifies crystal systems from X-ray diffraction patterns.

**Trained on:** 2,900+ inorganic crystal structures from the Materials 
Project database. XRD patterns simulated with pymatgen (Cu Kα, 20°–80° 2θ).

**Architecture:** 3 conv layers → global average pooling → dense output 
(~44K parameters).

**v1 test accuracy:** 49% across 7 classes (baseline 44%, random 14%).
""")

    with st.expander("How to use"):
        st.markdown("""
1. **Try an example** — real Materials Project sample from the training set
2. **Upload CSV** — with `two_theta` and `intensity` columns
3. **Paste values** — 2-column data for quick tests
""")

    with st.expander("Crystal systems"):
        st.markdown("""
Crystalline materials fall into 7 systems by unit cell geometry:

| System | Symmetry |
|---|---|
| Cubic | Highest — all angles 90°, all sides equal |
| Hexagonal | 6-fold symmetry axis |
| Tetragonal | Square base, elongated |
| Trigonal | 3-fold symmetry axis |
| Orthorhombic | Three unequal axes at 90° |
| Monoclinic | One tilted angle |
| Triclinic | Lowest — no perpendicular axes |
""")

    st.markdown("---")
    st.markdown("### Author")
    st.markdown("""
**Amba Prasad**  
Nanophysics Ph.D. Candidate  
UT Austin McCombs AI/ML PG  

[GitHub](#) · [LinkedIn](#)
""")
    st.markdown("---")
    st.caption("v1 — first deployment; v2 with class balancing planned.")


# =============================================================================
# MAIN
# =============================================================================
st.title("XRD Crystal System Classifier")
st.markdown(
    "Identify the crystal system of an inorganic material from its X-ray diffraction pattern "
    "using a 1D-CNN trained on Materials Project data."
)

model, model_error = load_model()
if model_error:
    st.error(f"⚠️ {model_error}")
    st.stop()

examples_data, examples_error = load_real_examples()
if examples_error:
    st.warning(f"⚠️ {examples_error}")


# --- Input mode selector ---
st.markdown("### Choose an input method")
available_modes = ["Try an example", "Upload CSV", "Paste values"] if examples_data else ["Upload CSV", "Paste values"]
input_mode = st.radio(
    "Input method",
    options=available_modes,
    horizontal=True,
    label_visibility="collapsed",
)

pattern_1d = None
input_label = None
true_class = None

# --- Mode 1: Try an example ---
if input_mode == "Try an example" and examples_data:
    col1, col2 = st.columns([1, 2])
    with col1:
        available = [c for c in CLASSES if c in examples_data["examples"]]
        example_class = st.selectbox(
            "Example crystal system",
            options=available,
            index=0,
            help="Real crystal structure from the Materials Project training set.",
        )
    with col2:
        ex_info = examples_data["examples"][example_class]
        st.info(
            f"**Real Materials Project sample**  \n"
            f"Compound: **{ex_info['formula']}**  \n"
            f"Materials Project ID: `{ex_info['sample_id']}`  \n"
            f"Space group: #{ex_info['sg_number']} · True crystal system: **{example_class}**"
        )

    ex_info = examples_data["examples"][example_class]
    pattern_1d = np.array(ex_info["intensity"], dtype=np.float32)
    input_label = f"{ex_info['formula']} ({ex_info['sample_id']})"
    true_class = example_class

# --- Mode 2: Upload CSV ---
elif input_mode == "Upload CSV":
    uploaded = st.file_uploader(
        "Upload a CSV with columns 'two_theta' and 'intensity'",
        type=["csv", "txt"],
        help="File should have 2 columns: 2θ (degrees) and intensity (any units — will be normalized).",
    )
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            if "two_theta" not in df.columns or "intensity" not in df.columns:
                st.error(f"CSV must have 'two_theta' and 'intensity' columns. Found: {list(df.columns)}")
            else:
                two_theta_arr = df["two_theta"].to_numpy(dtype=np.float64)
                intensity_arr = df["intensity"].to_numpy(dtype=np.float64)
                pattern_1d = normalize_pattern(resample_to_standard_axis(two_theta_arr, intensity_arr))
                input_label = f"Uploaded: {uploaded.name}"
        except Exception as e:
            st.error(f"Error reading CSV: {e}")

# --- Mode 3: Paste values ---
elif input_mode == "Paste values":
    st.caption("Paste two-column data (2θ, intensity) — one point per line, separated by commas/spaces/tabs.")
    pasted = st.text_area("Data", value="", height=150, placeholder="20.00, 0.02\n20.02, 0.03\n...")
    if pasted.strip():
        try:
            lines = pasted.strip().split("\n")
            data = []
            for line in lines:
                parts = line.replace(",", " ").replace("\t", " ").split()
                if len(parts) >= 2:
                    data.append((float(parts[0]), float(parts[1])))
            if not data:
                st.error("Could not parse any 2-column data.")
            else:
                arr = np.array(data)
                pattern_1d = normalize_pattern(resample_to_standard_axis(arr[:, 0], arr[:, 1]))
                input_label = f"Pasted: {len(data)} points"
        except Exception as e:
            st.error(f"Error parsing data: {e}")


# =============================================================================
# RESULTS
# =============================================================================
if pattern_1d is not None:
    st.markdown("---")

    predicted_class, probabilities = predict(model, pattern_1d)
    top_confidence = probabilities[predicted_class]

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("### Input XRD pattern")
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(TWO_THETA_AXIS, pattern_1d, color=CLASS_COLORS[predicted_class], linewidth=0.8)
        ax.set_xlabel("2θ (degrees)")
        ax.set_ylabel("Normalized intensity")
        ax.set_title(input_label or "")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(TWO_THETA_MIN, TWO_THETA_MAX)
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.markdown("### Prediction")
        st.markdown(f"## {predicted_class.capitalize()}")
        st.metric("Confidence", f"{top_confidence*100:.1f}%")

        if true_class is not None:
            st.markdown(f"**True class:** {true_class}")
            if predicted_class == true_class:
                st.success("✓ Correct prediction")
            else:
                st.warning(f"✗ Model predicted **{predicted_class}** — true class is **{true_class}**")
        else:
            if top_confidence < 0.4:
                st.warning("⚠️ Low confidence — model isn't very sure.")
            elif top_confidence < 0.7:
                st.info("ℹ️ Moderate confidence.")
            else:
                st.success("✓ High confidence.")

    # Full probability breakdown
    st.markdown("### Confidence across all crystal systems")
    prob_df = pd.DataFrame({
        "Crystal system": list(probabilities.keys()),
        "Probability": list(probabilities.values()),
    }).sort_values("Probability", ascending=False)

    fig2, ax2 = plt.subplots(figsize=(9, 3.5))
    bars = ax2.barh(
        prob_df["Crystal system"],
        prob_df["Probability"],
        color=[CLASS_COLORS[c] for c in prob_df["Crystal system"]],
    )
    ax2.set_xlabel("Predicted probability")
    ax2.set_xlim(0, 1)
    ax2.invert_yaxis()
    for bar, val in zip(bars, prob_df["Probability"]):
        ax2.text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.1%}", va="center", fontsize=9)
    ax2.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig2)

    # Honest limitations
    with st.expander("Model limitations (honest disclaimer)"):
        st.markdown("""
This is a **v1 model** with known limitations, being iteratively improved:

- **Overall test accuracy**: 49% (beats 44% linear baseline and 14% random-guess floor)
- **Known weakness**: The `tetragonal` class is under-represented in training data 
  (167 samples vs. ~500 for others), so the model tends to misclassify tetragonal 
  samples as monoclinic or orthorhombic. Class-balanced training in v2 will address this.
- **Physics-consistent errors**: Confusions happen between chemically similar classes 
  (monoclinic ↔ triclinic, hexagonal ↔ trigonal) — expected because these classes share 
  crystal-structural features.
- **v2 planned improvements**: class-weighted loss + longer training + learning rate 
  scheduling → target 65–75% test accuracy.

**Use case**: This is a portfolio demonstration of applying deep learning to materials 
characterization data. For production use in a research lab, additional validation and 
improvements would be needed.
""")


# =============================================================================
# FOOTER
# =============================================================================
st.markdown("---")
st.caption(
    "Built by Amba Prasad · Model: 1D-CNN (44K parameters) · "
    "Training data: Materials Project via pymatgen · "
    "Deployed on Streamlit Community Cloud"
)
