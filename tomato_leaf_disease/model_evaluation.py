import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from preprocessing import create_generators


# Load dataset generators
train_gen, val_gen = create_generators()

class_names = list(train_gen.class_indices.keys())


# -----------------------------
# Function to evaluate model
# -----------------------------
def evaluate_model(model_path):

    print("\nLoading model:", model_path)

    model = tf.keras.models.load_model(model_path)

    predictions = model.predict(val_gen)

    y_pred = np.argmax(predictions, axis=1)

    y_true = val_gen.classes


    print("\nClassification Report\n")

    print(classification_report(y_true, y_pred, target_names=class_names))


    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8,6))

    sns.heatmap(cm,
                annot=True,
                fmt="d",
                xticklabels=class_names,
                yticklabels=class_names,
                cmap="Blues")

    plt.title("Confusion Matrix")

    plt.xlabel("Predicted")

    plt.ylabel("Actual")

    plt.show()


# -----------------------------
# Compare models
# -----------------------------
def compare_models():

    models = [
        "model/cnn_model.h5",
        "model/mobilenet_model.h5",
        "model/resnet_model.h5"
    ]

    accuracies = []

    for model_path in models:

        model = tf.keras.models.load_model(model_path)

        loss, acc = model.evaluate(val_gen)

        accuracies.append(acc)


    model_names = ["CNN", "MobileNetV2", "ResNet50"]

    plt.figure()

    plt.bar(model_names, accuracies)

    plt.title("Model Accuracy Comparison")

    plt.ylabel("Validation Accuracy")

    plt.savefig("graphs/model_accuracy.png")

    plt.close()


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":

    evaluate_model("model/resnet_model.h5")

    compare_models()