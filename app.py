# 1. Gerekli kütüphanelerin yüklenmesi

import streamlit as st
import numpy as np
import pickle as pkl
import tensorflow as tf

from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing import image
from numpy.linalg import norm
from PIL import Image
from pathlib import Path

# 2. Dosya yollarının tanımlanması

BASE_DIR = Path(__file__).resolve().parent

# 3. Kaydedilen modellerin yüklenmesi

@st.cache_resource
def load_models():
    model = tf.keras.models.load_model(
        BASE_DIR / 'fashion_model.keras',
        compile=False
    )

    with open(BASE_DIR / 'neighbors_model.pkl', 'rb') as f:
        neighbors = pkl.load(f)

    with open(BASE_DIR / 'filenames.pkl', 'rb') as f:
        filenames = pkl.load(f)

    return model, neighbors, filenames


model, neighbors, filenames = load_models()

# 4. Görsellerden özellik çıkarılması

def extract_features_from_images(img, model):
    img = img.convert('RGB')
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_expand_dim = np.expand_dims(img_array, axis=0)
    img_preprocess = preprocess_input(img_expand_dim)
    result = model.predict(img_preprocess, verbose=0).flatten()
    norm_result = result / norm(result)

    return norm_result

    # 5. Benzer ürünlerin önerilmesi

def recommend_products(features, neighbors):
    distances, indices = neighbors.kneighbors([features])

    return distances, indices

    # 6. Streamlit web arayüzünün oluşturulması

st.set_page_config(
    page_title="Fashion AI",
    page_icon="👗",
    layout="wide"
)

st.title("👗 Fashion AI - Moda Ürünleri Öneri Sistemi")

st.write(
    "ResNet50 ve Nearest Neighbors kullanılarak "
    "geliştirilen yapay zekâ tabanlı moda öneri sistemi."
)

st.write(
    "Bir moda ürünü görseli yükleyerek "
    "benzer ürünleri keşfedebilirsiniz."
)

uploaded_file = st.file_uploader(
    "Ürün görselinizi yükleyiniz",
    type=["jpg", "jpeg", "png"]
)

# 7. Kullanıcı tarafından yüklenen görselin işlenmesi

if uploaded_file is not None:

    uploaded_image = Image.open(uploaded_file)

    st.subheader("Yüklenen Ürün Görseli")

    st.image(uploaded_image, width=250)

    if st.button("Benzer Ürünleri Bul"):

        with st.spinner("Benzer ürünler aranıyor..."):

            features = extract_features_from_images(
                uploaded_image, model
            )

            distances, indices = recommend_products(
                features, neighbors
            )

        # 8. Benzer ürünlerin görselleştirilmesi

        st.subheader("Size Önerilen Benzer Ürünler")

        recommendations = []

        for distance, idx in zip(distances[0], indices[0]):
            if distance > 0.00001:
                recommendations.append(idx)

        recommendations = recommendations[:5]

        cols = st.columns(5)

        for i, idx in enumerate(recommendations):

            product_path = BASE_DIR / filenames[idx].replace("\\", "/")

            with cols[i]:
                st.image(
                    str(product_path),
                    caption=f"Öneri {i+1}",
                    width=150
                )

        st.success("Benzer ürünler başarıyla bulundu!")         

        