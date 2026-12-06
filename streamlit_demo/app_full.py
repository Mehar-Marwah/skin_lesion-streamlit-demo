from pathlib import Path
from dataset import prepare_dataset

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Skin Lesion Classification")

# app_full.py is inside streamlit_demo. Its parent folder is HAM10000.
dataset_dir = Path(__file__).resolve().parent.parent


@st.cache_data(show_spinner="Finding HAM10000 photos…")
def load_gallery():
    prepare_dataset(dataset_dir)
    metadata = pd.read_csv(dataset_dir / "HAM10000_metadata.csv")
    image_paths = {}

    for part in (1, 2):
        folder = dataset_dir / f"HAM10000_images_part_{part}"
        for photo in folder.rglob("*"):
            if photo.suffix.lower() in {".jpg", ".jpeg"}:
                image_paths[photo.stem.upper()] = str(photo)

    image_ids = metadata["image_id"].str.strip().str.upper()
    metadata["image_path"] = image_ids.map(image_paths)
    return metadata


st.title("Skin Lesion Classification")
st.header("Browse HAM10000")

try:
    gallery = load_gallery()
except (OSError, ValueError) as exc:
    st.error(f"The HAM10000 gallery could not load. Please try again later. ({exc})")
    st.stop()
missing = gallery["image_path"].isna().sum()

if missing:
    st.error(f"{missing:,} photos are missing. Check both image folders.")
    st.stop()

st.caption(f"{len(gallery):,} photos available")
st.caption("HAM10000 by Tschandl, Rosendahl and Kittler, distributed through ISIC 2018 under CC BY-NC 4.0.")

lesion_types = ["All types", *sorted(gallery["dx"].unique())]
selected_type = st.selectbox("Filter by lesion type", lesion_types)

if selected_type != "All types":
    gallery = gallery[gallery["dx"] == selected_type]

photos = gallery.set_index("image_id")
image_id = st.selectbox("Choose a photo or type its ISIC ID", photos.index.tolist())
selected_photo = photos.loc[image_id]

st.image(selected_photo["image_path"], caption=image_id, width=420)
st.write(f"**Dataset label:** {selected_photo['dx']}")

# Match the output order used when training both models.
CLASS_CODES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


@st.cache_resource
def load_models():
    import tensorflow as tf

    return {
        "Model 1 · Equal weights": tf.keras.models.load_model(
            dataset_dir / "mobilenetv2_equal_weights.keras", compile=False
        ),
        "Model 2 · Class weights": tf.keras.models.load_model(
            dataset_dir / "mobilenetv2_class_weights.keras", compile=False
        ),
    }


def classify_photo(image_bytes):
    import tensorflow as tf

    try:
        image = tf.io.decode_image(
            image_bytes, channels=3, expand_animations=False
        )
    except (tf.errors.InvalidArgumentError, tf.errors.DataLossError):
        st.error("Could not read this image. Choose a valid JPG or PNG.")
        return

    # Resize just as we did during training. The saved models scale the pixels.
    batch = tf.expand_dims(tf.image.resize(image, (224, 224)), axis=0)

    st.image(image_bytes, caption="Photo classified by both models", width=420)
    for column, (name, model) in zip(st.columns(2), load_models().items()):
        scores = model(batch, training=False)[0].numpy()
        column.metric(name, CLASS_CODES[int(scores.argmax())])


if st.button("Classify selected HAM10000 photo"):
    classify_photo(Path(selected_photo["image_path"]).read_bytes())

st.divider()
st.header("Upload a new image")
st.caption("Use a dermoscopic JPG or PNG. Predictions are for educational use.")

upload = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"])

if upload is not None:
    if upload.size > 10 * 1024 * 1024:
        st.error("Choose an image that is 10 MB or smaller.")
    elif st.button("Classify uploaded photo"):
        classify_photo(upload.getvalue())
