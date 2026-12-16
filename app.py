
import streamlit as st
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path

from src.model import FashionCNN

# KONFIGURACIJA

st.set_page_config(
    page_title="Fashion MNIST Classifier",
    page_icon="👕",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "raw" / "fashion-mnist_test.csv"
MODEL_PATH = BASE_DIR / "results" / "final_model.pth"

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

# UČITAVANJE MODELA I PODATAKA

@st.cache_resource
def load_model():
    model = FashionCNN(
        conv_channels=(32, 64),
        fc_units=256,
        dropout=0.25
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


@st.cache_data
def load_test_data():
    df = pd.read_csv(DATA_PATH)

    labels = df["label"].to_numpy()
    images = df.drop(columns=["label"]).to_numpy(
        dtype=np.uint8
    )

    return images, labels


model = load_model()
images, labels = load_test_data()

# PREDIKCIJA

def predict_image(image_array):
    image_array = np.asarray(
        image_array,
        dtype=np.float32
    ).reshape(28, 28)

    image_array = image_array / 255.0

    tensor = torch.tensor(
        image_array,
        dtype=torch.float32
    ).reshape(1, 1, 28, 28)

    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

    predicted_class = int(
        torch.argmax(probabilities).item()
    )

    confidence = float(
        probabilities[predicted_class].item()
    )

    return predicted_class, confidence, probabilities.numpy()

# NASLOV

st.title("👕 Fashion-MNIST – klasifikacija odeće")

st.write(
    """
    Aplikacija koristi konvolucionu neuronsku mrežu (CNN)
    treniranu na Fashion-MNIST skupu podataka.

    Izaberite kategoriju i test sliku, a zatim pogledajte
    kako model klasifikuje izabrani primer.
    """
)

st.divider()

# IZBOR KATEGORIJE I SLIKE

st.header("1. Izaberite kategoriju odeće")

selected_class = st.selectbox(
    "Kategorija:",
    options=list(range(10)),
    format_func=lambda x: CLASS_NAMES[x]
)

class_indices = np.where(
    labels == selected_class
)[0]

st.write(
    f"Broj dostupnih test slika za ovu kategoriju: "
    f"**{len(class_indices)}**"
)

st.header("2. Izaberite test sliku")

selected_position = st.slider(
    "Primer iz izabrane kategorije:",
    min_value=0,
    max_value=min(len(class_indices) - 1, 99),
    value=0
)

image_index = int(class_indices[selected_position])

selected_image = images[image_index]
true_label = int(labels[image_index])

# PRIKAZ SLIKE

st.divider()

st.header("3. Analiza izabrane slike")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Ulazna slika")

    display_image = Image.fromarray(
        selected_image.reshape(28, 28)
    )

    display_image = display_image.resize(
        (280, 280),
        Image.Resampling.NEAREST
    )

    st.image(
        display_image,
        caption=f"Test primer #{image_index}",
        width=280
    )

    st.caption(
        f"Stvarna kategorija: {CLASS_NAMES[true_label]}"
    )

# REZULTAT KLASIFIKACIJE

predicted_class, confidence, probabilities = predict_image(
    selected_image
)

with col2:
    st.subheader("Rezultat modela")

    st.metric(
        label="Predviđena kategorija",
        value=CLASS_NAMES[predicted_class]
    )

    st.metric(
        label="Pouzdanost predikcije",
        value=f"{confidence * 100:.2f}%"
    )

    if predicted_class == true_label:
        st.success(
            "Model je uspešno klasifikovao sliku!"
        )
    else:
        st.error(
            f"Model nije pogodio. Stvarna kategorija je "
            f"{CLASS_NAMES[true_label]}."
        )


# VEROVATNOĆE ZA SVE KLASE

st.divider()

st.header("4. Verovatnoće za sve kategorije")

probability_df = pd.DataFrame({
    "Kategorija": CLASS_NAMES,
    "Verovatnoća (%)": probabilities * 100
})

probability_df = probability_df.sort_values(
    by="Verovatnoća (%)",
    ascending=False
)

fig, ax = plt.subplots(figsize=(10, 5))

ax.barh(
    probability_df["Kategorija"],
    probability_df["Verovatnoća (%)"]
)

ax.set_xlabel("Verovatnoća (%)")
ax.set_ylabel("Kategorija odeće")
ax.set_xlim(0, 100)
ax.set_title("Verovatnoće klasifikacije po kategorijama")
ax.invert_yaxis()

plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

# INFORMACIJE O MODELU

st.divider()

st.header("5. Informacije o modelu")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Arhitektura", "CNN")

with col2:
    st.metric("Broj klasa", "10")

with col3:
    st.metric("Test tačnost", "92.71%")

st.caption(
    "Model je treniran na Fashion-MNIST skupu podataka. "
    "Prikazane slike pripadaju originalnom test skupu."
)
