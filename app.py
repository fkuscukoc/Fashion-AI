# 1. Gerekli kütüphanelerin yüklenmesi

import streamlit as st
import numpy as np
import pickle as pkl
import tensorflow as tf
import kagglehub

from huggingface_hub import hf_hub_download
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing import image
from numpy.linalg import norm
from PIL import Image
from pathlib import Path

# 2. Streamlit sayfa ayarları

st.set_page_config(
    page_title="Fashion AI",
    page_icon="👗",
    layout="wide"
)

# 3. Hugging Face model deposu

REPO_ID = "KuscuKoc/Fashion-AI-Model"

# 4. Model dosyalarının indirilmesi ve yüklenmesi

@st.cache_resource
def load_models():

    token = st.secrets["HF_TOKEN"]

    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="fashion_model.keras",
        token=token
    )

    neighbors_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="neighbors_model.pkl",
        token=token
    )

    filenames_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="filenames.pkl",
        token=token
    )

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    with open(neighbors_path, "rb") as f:
        neighbors = pkl.load(f)

    with open(filenames_path, "rb") as f:
        filenames = pkl.load(f)

    return model, neighbors, filenames


# 5. Kaggle veri setinin indirilmesi

@st.cache_resource
def load_dataset():

    dataset_path = Path(
        kagglehub.dataset_download(
            "paramaggarwal/fashion-product-images-small"
        )
    )

    image_folders = [
        folder
        for folder in dataset_path.rglob("images")
        if folder.is_dir()
    ]

    for folder in image_folders:
        if (folder / "10000.jpg").exists():
            return folder

    raise FileNotFoundError(
        "Ürün görsellerinin bulunduğu klasör bulunamadı."
    )


# 6. Görsellerden özellik çıkarılması

def extract_features_from_images(img, model):

    img = img.convert("RGB")
    img = img.resize((224, 224))

    img_array = image.img_to_array(img)
    img_expand_dim = np.expand_dims(img_array, axis=0)
    img_preprocess = preprocess_input(img_expand_dim)

    result = model.predict(
        img_preprocess,
        verbose=0
    ).flatten()

    norm_result = result / norm(result)

    return norm_result


# 7. Benzer ürünlerin önerilmesi

def recommend_products(features, neighbors):

    distances, indices = neighbors.kneighbors(
        [features]
    )

    return distances, indices


# 8. Streamlit web arayüzü

st.title("👗 Fashion AI - Moda Ürünleri Öneri Sistemi")

st.write(
    "ResNet50 ve Nearest Neighbors kullanılarak "
    "geliştirilen yapay zekâ tabanlı moda öneri sistemi."
)

st.write(
    "Bir moda ürünü görseli yükleyerek "
    "benzer ürünleri keşfedebilirsiniz."
)

st.caption(
    "Geliştirici: Fatma Kuşçu Koç"
)

st.caption(
    "Veri seti: Fashion Product Images (Small) - Kaggle"
)

# 9. Kullanıcıdan görsel alınması

uploaded_file = st.file_uploader(
    "Ürün görselinizi yükleyiniz",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    uploaded_image = Image.open(uploaded_file)

    st.subheader("Yüklenen Ürün Görseli")
    st.image(uploaded_image, width=250)

    if st.button("Benzer Ürünleri Bul"):

        with st.spinner(
            "Modeller yükleniyor ve benzer ürünler aranıyor..."
        ):

            model, neighbors, filenames = load_models()

            features = extract_features_from_images(
                uploaded_image,
                model
            )

            distances, indices = recommend_products(
                features,
                neighbors
            )

            image_dir = load_dataset()

                # 10. Önerilerin görselleştirilmesi

        st.subheader("Size Önerilen Benzer Ürünler")

        recommendations = []

        for distance, idx in zip(
            distances[0],
            indices[0]
        ):
            if distance > 0.00001:
                recommendations.append(idx)

        recommendations = recommendations[:5]

        cols = st.columns(5)

        for i, idx in enumerate(recommendations):

            filename = Path(
                filenames[idx].replace("\\", "/")
            ).name

            product_path = image_dir / filename

            with cols[i]:

                if product_path.exists():

                    st.image(
                        str(product_path),
                        caption=f"Öneri {i+1}",
                        width=150
                    )

                else:
                    st.warning("Görsel bulunamadı.")

        if recommendations:
            st.success("Benzer ürünler başarıyla bulundu!")
        else:
            st.info("Uygun ürün önerisi bulunamadı.")
