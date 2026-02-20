import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.applications import EfficientNetB0




@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "best_efficientnet_model.h5",
        compile=False,
        custom_objects={"EfficientNetB0": EfficientNetB0}
    )
    return model

model = load_model()

IMG_SIZE = 224

CLASS_NAMES = [
    "Melanocytic Nevi",
    "Melanoma",
    "Benign Keratosis",
    "Basal Cell Carcinoma",
    "Actinic Keratosis",
    "Vascular Lesions",
    "Dermatofibroma"
]

st.title("🩺 Skin Cancer Detection System")
st.write("Upload a dermoscopic image to classify the skin lesion")

uploaded_file = st.file_uploader("Choose a skin image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    predictions = model.predict(img_array)
    class_index = np.argmax(predictions)

    predicted_class = CLASS_NAMES[class_index]
    confidence = float(predictions[0][class_index]) * 100

    st.success(f"Predicted Disease: **{predicted_class}**")
    st.info(f"Confidence: {confidence:.2f}%")

    st.subheader("Class Probabilities")
    for i, cls in enumerate(CLASS_NAMES):
        st.write(f"{cls}: {predictions[0][i]*100:.2f}%")