import streamlit as st
import numpy as np
from PIL import Image
import json
import tensorflow as tf
from tensorflow.keras.models import load_model

# -----------------------------
# FIX for compatibility (IMPORTANT)
# -----------------------------
tf.keras.utils.get_custom_objects().update({
    "Dense": tf.keras.layers.Dense
})

# -----------------------------
# Load Model & Labels
# -----------------------------
model = load_model(
    "cattle_breed_model.h5",
    compile=False,
    safe_mode=False
)

with open("labels.json") as f:
    class_indices = json.load(f)

class_labels = list(class_indices.keys())

# -----------------------------
# Resize with Padding (No Distortion)
# -----------------------------
def resize_with_padding(img, target_size=(224, 224)):
    old_size = img.size

    ratio = min(target_size[0] / old_size[0], target_size[1] / old_size[1])
    new_size = (int(old_size[0] * ratio), int(old_size[1] * ratio))

    img = img.resize(new_size, Image.LANCZOS)

    # black padding
    new_img = Image.new("RGB", target_size, (0, 0, 0))

    paste_position = (
        (target_size[0] - new_size[0]) // 2,
        (target_size[1] - new_size[1]) // 2
    )

    new_img.paste(img, paste_position)

    return new_img

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Cattle Breed Detection", layout="centered")

st.title("🐄 Cattle & Buffalo Breed Recognition")
st.write("Upload an image to detect the breed")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")

    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img_processed = resize_with_padding(img)
    img_array = np.array(img_processed) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    with st.spinner("Predicting..."):
        predictions = model.predict(img_array)

    predicted_class = class_labels[np.argmax(predictions)]
    confidence = np.max(predictions)

    # Show result
    st.success(f"Prediction: {predicted_class}")
    st.write(f"Confidence: {confidence:.2f}")

    # -----------------------------
    # Top 3 Predictions
    # -----------------------------
    st.subheader("Top 3 Predictions")

    top3 = np.argsort(predictions[0])[-3:][::-1]

    for i in top3:
        st.write(f"{class_labels[i]}: {predictions[0][i]:.2f}")