import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import matplotlib.pyplot as plt

# === Load Model ===
MODEL_PATH = "model/gender_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# === Konfigurasi Halaman ===
st.set_page_config(page_title="Gender Detection + Image Processing", layout="wide")
st.title("🧠 Gender Detection + Image Processing")
st.write("Upload gambar (bebas) untuk melihat tahapan pengolahan citra dan hasil deteksi gender.")

# === Upload Gambar ===
uploaded_file = st.file_uploader("Pilih gambar...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    img_array = np.array(image)

    st.image(image, caption="Gambar Asli", use_container_width=True)

    # === 🎨 Transformasi Warna (RGB & HSV) ===
    st.markdown("---")
    st.subheader("🎨 Transformasi Warna")

    # RGB sudah otomatis dari upload, tapi tetap ditampilkan ulang
    st.image(img_array, caption="Citra dalam Format RGB", use_container_width=True)

    # Konversi ke HSV
    hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
    st.image(hsv, caption="Citra dalam Format HSV", use_container_width=True)

    # === Grayscale ===
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    st.subheader("🌫️ Citra Grayscale")
    st.image(gray, caption="Hasil Konversi Grayscale", use_container_width=True)

    # === Tahapan Filtering ===
    st.markdown("---")
    st.subheader("🧹 Tahapan Filtering")

    gaussian = cv2.GaussianBlur(img_array, (7,7), 0)
    st.image(gaussian, caption="Gaussian Blur", use_container_width=True)

    median = cv2.medianBlur(img_array, 5)
    st.image(median, caption="Median Blur", use_container_width=True)

    mean = cv2.blur(img_array, (5,5))
    st.image(mean, caption="Mean Blur", use_container_width=True)

    # === Histogram Equalization ===
    st.markdown("---")
    st.subheader("📊 Histogram Equalization")

    equalized = cv2.equalizeHist(gray)

    col1, col2 = st.columns(2)
    with col1:
        st.image(gray, caption="Citra Grayscale Asli", use_container_width=True)
    with col2:
        st.image(equalized, caption="Setelah Histogram Equalization", use_container_width=True)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    ax[0].hist(gray.ravel(), bins=256, color='gray')
    ax[0].set_title("Histogram Asli")
    ax[1].hist(equalized.ravel(), bins=256, color='gray')
    ax[1].set_title("Histogram Equalized")
    st.pyplot(fig)

    # === Operasi Morfologi ===
    st.markdown("---")
    st.subheader("⚙️ Operasi Morfologi")

    kernel = np.ones((5,5), np.uint8)

    erosion = cv2.erode(gray, kernel, iterations=1)
    dilation = cv2.dilate(gray, kernel, iterations=1)
    opening = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
    closing = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)

    col1, col2 = st.columns(2)
    with col1:
        st.image(erosion, caption="Erosi", use_container_width=True)
        st.image(opening, caption="Opening", use_container_width=True)
    with col2:
        st.image(dilation, caption="Dilasi", use_container_width=True)
        st.image(closing, caption="Closing", use_container_width=True)

    # === Edge Detection ===
    st.markdown("---")
    st.subheader("🪄 Edge Detection (Canny)")
    edges = cv2.Canny(gray, 100, 200)
    st.image(edges, caption="Citra Hasil Deteksi Tepi (Canny)", use_container_width=True)

    # === Hasil Deteksi Gender ===
    st.markdown("---")
    st.subheader("🧬 Hasil Deteksi Gender")

    img_resized = image.resize((150, 150))
    img_pred = np.array(img_resized) / 255.0
    img_pred = np.expand_dims(img_pred, axis=0)

    prediction = model.predict(img_pred)[0][0]
    label = "Male 👨" if prediction < 0.5 else "Female 👩"

    st.success(f"Hasil Prediksi: {label}")
