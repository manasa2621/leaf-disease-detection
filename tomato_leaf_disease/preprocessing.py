import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DATASET_PATH = "dataset"

IMG_SIZE = (224,224)

BATCH_SIZE = 32


def create_generators():

    datagen = ImageDataGenerator(

        rescale=1./255,
        rotation_range=25,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2

    )

    train_generator = datagen.flow_from_directory(

        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training"

    )

    validation_generator = datagen.flow_from_directory(

        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation"

    )

    return train_generator, validation_generator


if __name__ == "__main__":

    train_gen, val_gen = create_generators()

    print("Train Images:", train_gen.samples)
    print("Validation Images:", val_gen.samples)