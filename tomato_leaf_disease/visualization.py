import os
import matplotlib
matplotlib.use("Agg")  # Prevent Tkinter GUI errors

import cv2
import matplotlib.pyplot as plt
from preprocessing import create_generators


DATASET_PATH = "dataset"
GRAPH_PATH = "graphs"

# Create graph directory if not exists
os.makedirs(GRAPH_PATH, exist_ok=True)


# -------------------------------------------------
# 1️⃣ Dataset Distribution Graph
# -------------------------------------------------
def dataset_distribution():

    classes = os.listdir(DATASET_PATH)

    counts = []

    for cls in classes:

        path = os.path.join(DATASET_PATH, cls)

        counts.append(len(os.listdir(path)))

    plt.figure(figsize=(10,5))

    plt.bar(classes, counts)

    plt.xticks(rotation=90)

    plt.title("Dataset Distribution")

    plt.xlabel("Disease Classes")

    plt.ylabel("Number of Images")

    save_path = os.path.join(GRAPH_PATH,"dataset_distribution.png")

    plt.tight_layout()

    plt.savefig(save_path)

    plt.close()

    print("Saved:", save_path)


# -------------------------------------------------
# 2️⃣ Sample Images Visualization
# -------------------------------------------------
def show_sample_images():

    classes = os.listdir(DATASET_PATH)

    plt.figure(figsize=(12,8))

    for i, cls in enumerate(classes[:6]):

        folder = os.path.join(DATASET_PATH, cls)

        img_name = os.listdir(folder)[0]

        img_path = os.path.join(folder, img_name)

        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        plt.subplot(2,3,i+1)

        plt.imshow(img)

        plt.title(cls)

        plt.axis("off")

    save_path = os.path.join(GRAPH_PATH,"sample_images.png")

    plt.tight_layout()

    plt.savefig(save_path)

    plt.close()

    print("Saved:", save_path)


# -------------------------------------------------
# 3️⃣ Augmented Images Visualization
# -------------------------------------------------
def show_augmented_images():

    train_gen, _ = create_generators()

    images, labels = next(train_gen)

    plt.figure(figsize=(10,8))

    for i in range(6):

        plt.subplot(2,3,i+1)

        plt.imshow(images[i])

        plt.axis("off")

    save_path = os.path.join(GRAPH_PATH,"augmented_images.png")

    plt.tight_layout()

    plt.savefig(save_path)

    plt.close()

    print("Saved:", save_path)


# -------------------------------------------------
# MAIN
# -------------------------------------------------
if __name__ == "__main__":

    print("Generating visualization graphs...")

    dataset_distribution()

    show_sample_images()

    show_augmented_images()

    print("All graphs saved in /graphs folder.")