import tensorflow as tf
from tensorflow.keras import layers, models


def build_alexnet(input_shape=(32, 32, 3), num_classes=10) -> tf.keras.Model:
    """
    Construye una AlexNet adaptada a imágenes pequeñas.

    Args:
        input_shape: Tupla (alto, ancho, canales).
        num_classes: Número de clases de salida.

    Returns:
        Modelo de Keras compilado (sin compilar — la compilación va en train.py).
    """
    inputs = tf.keras.Input(shape=input_shape, name="input")

    # ── Bloque 1 ──────────────────────────────────────────────────────────────
    # Original: Conv 11×11, stride 4. Aquí stride 1 por el tamaño reducido.
    x = layers.Conv2D(96, kernel_size=3, strides=1, padding="same",
                      activation="relu", name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.MaxPooling2D(pool_size=2, strides=2, name="pool1")(x)

    # ── Bloque 2 ──────────────────────────────────────────────────────────────
    x = layers.Conv2D(256, kernel_size=3, padding="same",
                      activation="relu", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.MaxPooling2D(pool_size=2, strides=2, name="pool2")(x)

    # ── Bloque 3 ──────────────────────────────────────────────────────────────
    x = layers.Conv2D(384, kernel_size=3, padding="same",
                      activation="relu", name="conv3")(x)

    # ── Bloque 4 ──────────────────────────────────────────────────────────────
    x = layers.Conv2D(384, kernel_size=3, padding="same",
                      activation="relu", name="conv4")(x)

    # ── Bloque 5 ──────────────────────────────────────────────────────────────
    x = layers.Conv2D(256, kernel_size=3, padding="same",
                      activation="relu", name="conv5")(x)
    x = layers.MaxPooling2D(pool_size=2, strides=2, name="pool3")(x)

    # ── Clasificador (Fully Connected) ────────────────────────────────────────
    x = layers.Flatten(name="flatten")(x)

    x = layers.Dense(4096, activation="relu", name="fc1")(x)
    x = layers.Dropout(0.5, name="drop1")(x)

    x = layers.Dense(4096, activation="relu", name="fc2")(x)
    x = layers.Dropout(0.5, name="drop2")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="AlexNet_CIFAR10")
    return model


if __name__ == "__main__":
    # Prueba rápida: imprime el resumen del modelo
    model = build_alexnet()
    model.summary()