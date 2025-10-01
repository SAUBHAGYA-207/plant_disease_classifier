import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
from tensorflow.keras.models import load_model

# Path to model directory
MODEL_DIR = "trained_models"

# Disease class labels (update as per your training)
disease_classes = {
    "Potato": ["Early Blight", "Late Blight", "Healthy"],
    "Tomato": [
        'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___healthy',
        'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
        'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
        'Tomato___Tomato_mosaic_virus', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus'
    ],
    "Corn": ["Cercospora Leaf Spot", "Common Rust", "Northern Leaf Blight", "Healthy"],
    "Apple":['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy'],
    "Grape":['Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___healthy', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)']
}

# Streamlit UI
st.title("🌾 Crop Disease Classification")
st.write("Upload a leaf image to classify the disease.")

# Dropdown for crop selection
crop = st.selectbox("Select Crop", list(disease_classes.keys()))

# File uploader
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image")

    # Center-align Predict button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("Predict", use_container_width=True):
            # Preprocess image
            img = image.resize((224, 224))  # Resize to model input size
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # Load respective model
            model_path = os.path.join(MODEL_DIR, f"{crop}_resnet50.h5")  # adjust name if EfficientNet used
            if not os.path.exists(model_path):
                st.error(f"⚠️ Model file not found for {crop}: {model_path}")
            else:
                model = load_model(model_path)

                # Make prediction
                predictions = model.predict(img_array)
                predicted_class = np.argmax(predictions[0])
                confidence = np.max(predictions[0])

                # Display result
                st.success(f"**Prediction:** {disease_classes[crop][predicted_class]} "
                           f"({confidence*100:.2f}% confidence)")
