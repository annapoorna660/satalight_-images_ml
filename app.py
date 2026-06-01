import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.title("Measure Quantity of Crop from Satellite Images")

st.write("Upload a satellite image to estimate crop quantity")

# Upload image
uploaded_file = st.file_uploader(
    "Upload Satellite Image",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file is not None:

    # Open image
    image = Image.open(uploaded_file)

    # Convert image to numpy array
    image_np = np.array(image)

    # Resize image
    image_np = cv2.resize(image_np, (500, 500))

    # Display original image
    st.image(image_np, caption="Uploaded Satellite Image")

    # Convert RGB to HSV
    hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)

    # Green color range
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([90, 255, 255])

    # Create mask
    mask = cv2.inRange(hsv, lower_green, upper_green)

    # Calculate crop pixels
    crop_pixels = np.sum(mask > 0)

    # Total pixels
    total_pixels = mask.size

    # Crop percentage
    crop_percentage = (crop_pixels / total_pixels) * 100

    # Estimate quantity
    estimated_quantity = crop_percentage * 10

    # Display mask
    st.image(mask, caption="Detected Crop Area")

    # Results
    st.subheader("Prediction Results")

    st.write(f"Crop Area Percentage: {crop_percentage:.2f}%")

    st.success(
        f"Estimated Crop Quantity: {estimated_quantity:.2f} Tons"
    )