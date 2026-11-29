from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Skin Lesion Classification Study")

demo_dir = Path(__file__).resolve().parent
samples = pd.read_csv(demo_dir / "sample_predictions.csv").set_index("image_id")

lesion_names = {
    "akiec": "Actinic keratoses and intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}

st.title("Skin Lesion Classification")
st.caption("MobileNetV2 comparison on selected HAM10000 test images")

image_id = st.selectbox("Choose a test image", samples.index.tolist())
sample = samples.loc[image_id]

st.image(str(demo_dir / sample["image_file"]), caption=image_id, width=420)

actual, baseline, weighted = st.columns(3)

with actual:
    st.markdown("**Dataset label**")
    st.write(lesion_names[sample["actual_label"]])

with baseline:
    st.markdown("**Model 1 · Equal weights**")
    st.write(lesion_names[sample["model_1_prediction"]])
    st.caption("Correct" if sample["model_1_prediction"] == sample["actual_label"] else "Incorrect")

with weighted:
    st.markdown("**Model 2 · Class weights**")
    st.write(lesion_names[sample["model_2_prediction"]])
    st.caption("Correct" if sample["model_2_prediction"] == sample["actual_label"] else "Incorrect")

st.caption("Educational demo using precomputed predictions from the HAM10000 test set.")
