import tensorflow as tf
import matplotlib.pyplot as plt
from preprocessing import create_generators

IMG_SIZE = (224,224)

train_gen, val_gen = create_generators()

num_classes = train_gen.num_classes


# -----------------------
# 1. CNN MODEL
# -----------------------

def build_cnn():

    model = tf.keras.Sequential([

        tf.keras.layers.Conv2D(32,(3,3),activation="relu",input_shape=(224,224,3)),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(64,(3,3),activation="relu"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(128,(3,3),activation="relu"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(128,activation="relu"),
        tf.keras.layers.Dense(num_classes,activation="softmax")

    ])

    return model


# -----------------------
# 2. MobileNetV2
# -----------------------

def build_mobilenet():

    base = tf.keras.applications.MobileNetV2(

        weights="imagenet",
        include_top=False,
        input_shape=(224,224,3)

    )

    base.trainable = False

    model = tf.keras.Sequential([

        base,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(128,activation="relu"),
        tf.keras.layers.Dense(num_classes,activation="softmax")

    ])

    return model


# -----------------------
# 3. ResNet50
# -----------------------

def build_resnet():

    base = tf.keras.applications.ResNet50(

        weights="imagenet",
        include_top=False,
        input_shape=(224,224,3)

    )

    base.trainable = False

    model = tf.keras.Sequential([

        base,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(256,activation="relu"),
        tf.keras.layers.Dense(num_classes,activation="softmax")

    ])

    return model


# -----------------------
# TRAIN FUNCTION
# -----------------------

def train_model(model,name):

    model.compile(

        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]

    )

    history = model.fit(

        train_gen,
        validation_data=val_gen,
        epochs=5

    )

    model.save(f"model/{name}.h5")

    return history


# -----------------------
# GRAPH FUNCTION
# -----------------------

def plot_history(history,title):

    plt.plot(history.history["accuracy"])
    plt.plot(history.history["val_accuracy"])

    plt.title(title)
    plt.ylabel("Accuracy")
    plt.xlabel("Epoch")

    plt.legend(["Train","Validation"])

    plt.show()


# -----------------------
# MAIN
# -----------------------

if __name__ == "__main__":

    print("Training CNN")

    cnn = build_cnn()
    hist1 = train_model(cnn,"cnn_model")
    plot_history(hist1,"CNN Accuracy")


    print("Training MobileNetV2")

    mobilenet = build_mobilenet()
    hist2 = train_model(mobilenet,"mobilenet_model")
    plot_history(hist2,"MobileNet Accuracy")


    print("Training ResNet50")

    resnet = build_resnet()
    hist3 = train_model(resnet,"resnet_model")
    plot_history(hist3,"ResNet Accuracy")

    print("Training Completed")