import streamlit as st
from PIL import Image
import os

st.title("QA Pipeline POC - Stage 4 Dashboard (Hello World)")

st.markdown("This confirms Streamlit is running correctly for Phase 0.")

uploaded_file = st.file_uploader("Upload a test image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)
    st.success("Image loaded successfully!")
    st.write(f"Size: {image.size}, Mode: {image.mode}")

if st.button("Click me"):
    st.balloons()
    st.write("Streamlit is working!")

st.info("Phase 0: Streamlit smoke test PASSED")
