import streamlit as st
import numpy as np
import cv2
from PIL import Image
from pathlib import Path
from src.preprocessing.image_ops import preprocess_image
from src.preprocessing.segmentation import segment_digits, draw_boxes
from src.inference import load_model, predict_array
from src.data.labels import display_digit

st.set_page_config(page_title="Arabic Digit Recognition", page_icon="🔢", layout="wide")
st.title("Arabic-Indic Handwritten Digit Recognition")
st.write("Upload a handwritten digit or a multi-digit image. The app segments the image and predicts each detected digit.")

model_choice = st.selectbox("Choose model", ["Custom CNN", "ResNet18"])
model_key = "cnn" if model_choice == "Custom CNN" else "resnet18"
checkpoint = Path(f"artifacts/{model_key}_best.pth")
if not checkpoint.exists():
    st.warning(f"Checkpoint not found: {checkpoint}. Train the selected model first.")
    st.stop()

uploaded = st.file_uploader("Upload image", type=["png", "jpg", "jpeg", "bmp"])
direction = st.radio("Reading order", ["Left to right", "Right to left"], horizontal=True)
if uploaded:
    pil = Image.open(uploaded).convert("RGB")
    image = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    digits, binary = segment_digits(image, reading_order="ltr" if direction == "Left to right" else "rtl")
    annotated = draw_boxes(image, digits)
    c1,c2,c3 = st.columns(3)
    c1.image(pil, caption="Original image", use_container_width=True)
    c2.image(binary, caption="Thresholded image", clamp=True, use_container_width=True)
    c3.image(cv2.cvtColor(annotated,cv2.COLOR_BGR2RGB), caption="Detected bounding boxes", use_container_width=True)
    if not digits:
        st.error("No digit components detected. Try a clearer image with dark digits on a light background.")
    else:
        model, device = load_model(model_key, str(checkpoint))
        results=[]
        cols=st.columns(min(5,len(digits)))
        for i,item in enumerate(digits):
            label,confidence,_=predict_array(item["image"],model,device)
            results.append(display_digit(label))
            cols[i%len(cols)].image(item["image"],caption=f"Digit {i+1}",clamp=True,use_container_width=True)
            cols[i%len(cols)].write(f"Prediction: **{display_digit(label)}**")
            cols[i%len(cols)].write(f"Confidence: {confidence:.1%}")
        st.subheader("Recognized sequence")
        st.success("".join(results))
        st.caption(f"Detected components: {len(results)}")
