import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
from preprocessing import create_generators

st.set_page_config(page_title="AI Leaf Disease Detection", layout="wide")

st.title("🌿 AI Leaf Disease Detection System")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

train_gen, val_gen = create_generators()

class_names = list(train_gen.class_indices.keys())

# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

cnn_model = tf.keras.models.load_model("model/cnn_model.h5")
mobilenet_model = tf.keras.models.load_model("model/mobilenet_model.h5")
resnet_model = tf.keras.models.load_model("model/resnet_model.h5")

models = {
    "CNN": cnn_model,
    "MobileNetV2": mobilenet_model,
    "ResNet50": resnet_model
}

# --------------------------------------------------
# TREATMENT SUGGESTIONS
# --------------------------------------------------

treatment = {
    "Tomato__Target_Spot": "Use fungicides like chlorothalonil and remove infected leaves.",
    "Tomato__Tomato_mosaic_virus": "Remove infected plants and control insect vectors.",
    "Tomato__Tomato_YellowLeaf_Curl_Virus": "Use resistant varieties and control whiteflies.",
    "Tomato_healthy": "Plant is healthy. Maintain proper irrigation and nutrients."
}

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Model Analysis", "Graphs", "Disease Detection"]
)

# --------------------------------------------------
# MODEL ANALYSIS PAGE
# --------------------------------------------------

if page == "Model Analysis":

    st.header("Model Performance")

    accuracies = []

    for name, model in models.items():

        loss, acc = model.evaluate(val_gen, verbose=0)

        accuracies.append(acc)

        st.write(f"{name} Accuracy: {acc:.4f}")

    best_index = np.argmax(accuracies)

    best_model_name = list(models.keys())[best_index]

    st.success(f"Best Model Based on Validation Accuracy: {best_model_name}")

    fig, ax = plt.subplots()

    ax.bar(models.keys(), accuracies)

    ax.set_title("Model Accuracy Comparison")

    ax.set_ylabel("Accuracy")

    st.pyplot(fig)

# --------------------------------------------------
# GRAPH DASHBOARD
# --------------------------------------------------

if page == "Graphs":

    st.header("Dataset & Training Visualizations")

    graph_folder = "graphs"

    if os.path.exists(graph_folder):

        graphs = os.listdir(graph_folder)

        for g in graphs:

            st.image(f"{graph_folder}/{g}", caption=g)

    else:

        st.warning("Graphs folder not found")

# --------------------------------------------------
# DISEASE DETECTION PAGE
# --------------------------------------------------

if page == "Disease Detection":

    st.header("Upload Leaf Image")

    uploaded_file = st.file_uploader(
        "Upload Leaf Image",
        type=["jpg","jpeg","png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file)

        st.image(image, caption="Uploaded Leaf Image", width=300)

        img = image.resize((224,224))

        img_array = np.array(img)/255.0

        img_array = np.expand_dims(img_array, axis=0)

        st.subheader("Model Predictions")

        best_model = None
        best_confidence = 0
        best_label = None

        for name, model in models.items():

            prediction = model.predict(img_array)

            confidence = np.max(prediction)

            predicted_class = class_names[np.argmax(prediction)]

            st.write(f"{name} → {predicted_class} ({confidence*100:.2f}%)")

            if confidence > best_confidence:

                best_confidence = confidence
                best_model = name
                best_label = predicted_class

        st.success(f"Best Model Selected: {best_model}")

        st.subheader("Final Prediction")

        st.write(best_label)

        st.subheader("Confidence")

        st.write(f"{best_confidence*100:.2f}%")

        st.progress(float(best_confidence))

        st.subheader("Recommended Treatment")

        st.write(treatment.get(best_label,"No treatment info available"))