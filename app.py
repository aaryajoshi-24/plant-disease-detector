import streamlit as st             
from PIL import Image              
import os                         
from utils import predict_image   

# App title and description
st.title("🌿 Plant Disease Detection System")
st.write("Upload a leaf image, and the model will classify it as Healthy or Diseased.")

# Upload image from user
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

# If image is uploaded
if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")          # open image
    st.image(img, caption="Uploaded Leaf Image", use_container_width=True)  # display image

    # Save image temporarily for prediction
    temp_path = "temp_image.jpg"
    img.save(temp_path)

    # Get prediction from model
    label, confidence = predict_image(temp_path)

    # Show prediction result
    st.success(f"Prediction: **{label}**")
    st.info(f"Confidence: **{confidence * 100:.2f}%**")

    # Remove temporary file
    os.remove(temp_path)
