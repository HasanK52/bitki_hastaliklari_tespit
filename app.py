# -*- coding: utf-8 -*-

import streamlit as st
st.set_page_config(
    layout="wide",
    page_title="Bitki Hastalıkları Tanıma",
    page_icon="🌿"
)

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pickle
import torch
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt

from remove import remove_background

# =========================
# BAŞLIK
# =========================
st.markdown(
    "<h1 style='text-align: center;'>🌿 Bitki Hastalıkları Tanıma Sistemi</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align: center;'>Önce bitki türünü seçin, ardından yaprak görüntüsünden hastalık tahmini alın.</p>",
    unsafe_allow_html=True
)
st.divider()

# =========================
# MODEL YÜKLEME
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.mobilenet_v2(pretrained=False)
model.classifier[1] = torch.nn.Linear(
    model.classifier[1].in_features, 25
)
model.load_state_dict(
    torch.load("bitki_model.pth", map_location=device)
)
model.to(device)
model.eval()

# =========================
# SINIFLAR
# =========================
with open("class_to_idx.pkl", "rb") as f:
    class_to_idx = pickle.load(f)

idx_to_class = {v: k for k, v in class_to_idx.items()}

# =========================
# BİTKİ → SINIF EŞLEME
# =========================
plant_classes = {
    "Tomato": [],
    "Potato": [],
    "Grape": [],
    "Corn": [],
    "Apple": []
}

for idx, class_name in idx_to_class.items():
    for plant in plant_classes.keys():
        if class_name.lower().startswith(plant.lower()):
            plant_classes[plant].append(idx)

# =========================
# TRANSFORM
# =========================
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================
# TAHMİN FONKSİYONU
# =========================
def predict_image(image, selected_plant):
    pil_image = Image.fromarray(image)
    if pil_image.mode == "RGBA":
        pil_image = pil_image.convert("RGB")

    image_tensor = transform(pil_image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy().flatten()

        allowed_indices = plant_classes[selected_plant]
        filtered_probs = {i: probs[i] for i in allowed_indices}
        best_idx = max(filtered_probs, key=filtered_probs.get)

        return idx_to_class[best_idx], probs

# =========================
# OLASILIK GRAFİĞİ
# =========================
def show_prediction_probs(probs, selected_plant):
    allowed_indices = plant_classes[selected_plant]

    filtered = [(idx_to_class[i], probs[i]) for i in allowed_indices]
    filtered.sort(key=lambda x: x[1], reverse=True)

    top_k = min(5, len(filtered))
    labels = [x[0] for x in filtered[:top_k]]
    values = [x[1] * 100 for x in filtered[:top_k]]

    st.subheader("🔍 Seçilen Bitkiye Göre En Olası Hastalıklar")

    fig, ax = plt.subplots()
    ax.barh(labels[::-1], values[::-1], color="forestgreen")
    ax.set_xlabel("Olasılık (%)")
    ax.set_xlim(0, 100)
    st.pyplot(fig)

# =========================
# BİTKİ SEÇİMİ
# =========================
st.subheader("🌱 Bitki Türü Seçimi")

selected_plant = st.selectbox(
    "Lütfen bitki türünü seçin:",
    ["Tomato", "Potato", "Grape", "Corn", "Apple"]
)

st.divider()

# =========================
# SEKMELER
# =========================
tab1, tab2, tab3 = st.tabs([
    "📁 Görsel Yükle",
    "📸 Kamera ile Tahmin",
    "📊 Eğitim Grafikleri"
])

# =========================
# TAB 1 – DOSYA YÜKLE
# =========================
with tab1:
    uploaded_file = st.file_uploader(
        "🖼️ Yaprak görüntüsü yükleyin",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        file_bytes = uploaded_file.read()
        image_rgb = remove_background(file_bytes)

        pred_class, probs = predict_image(
            image_rgb, selected_plant
        )

        st.image(
            image_rgb,
            caption="Yüklenen Görsel (Arka Plan Temizlenmiş)",
            use_container_width=True
        )

        st.success(f"✅ Tahmin: **{pred_class}**")
        show_prediction_probs(probs, selected_plant)

# =========================
# TAB 2 – KAMERA
# =========================
with tab2:
    camera_image = st.camera_input("📷 Yaprak fotoğrafı çekin")

    if camera_image:
        file_bytes = camera_image.read()
        image_rgb = remove_background(file_bytes)

        pred_class, probs = predict_image(
            image_rgb, selected_plant
        )

        st.image(
            image_rgb,
            caption="Kamera Görseli (Arka Plan Temizlenmiş)",
            use_container_width=True
        )

        st.success(f"📸 Tahmin: **{pred_class}**")
        show_prediction_probs(probs, selected_plant)

# =========================
# TAB 3 – GRAFİKLER
# =========================
with tab3:
    try:
        with open("history.pkl", "rb") as f:
            history = pickle.load(f)

        st.subheader("📈 Doğruluk (Accuracy)")
        fig1, ax1 = plt.subplots()
        ax1.plot(history["train_accuracy"], label="Eğitim")
        ax1.plot(history["val_accuracy"], label="Doğrulama")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Doğruluk (%)")
        ax1.legend()
        st.pyplot(fig1)

        st.subheader("📉 Kayıp (Loss)")
        fig2, ax2 = plt.subplots()
        ax2.plot(history["train_loss"], label="Eğitim")
        ax2.plot(history["val_loss"], label="Doğrulama")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Kayıp")
        ax2.legend()
        st.pyplot(fig2)

        st.subheader("🧩 Confusion Matrix")
        if os.path.exists("confusion_matrix.png"):
            st.image(
                "confusion_matrix.png",
                caption="Confusion Matrix",
                use_container_width=True
            )
        else:
            st.warning("⚠️ Confusion matrix bulunamadı.")

    except Exception:
        st.warning("⚠️ Eğitim geçmişi veya grafikler bulunamadı.")
