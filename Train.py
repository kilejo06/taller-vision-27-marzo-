import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from Model import build_alexnet
from data_loader import load_cifar10
from Evaluate import evaluate_and_save


# ─── Configuración ────────────────────────────────────────────────────────────
EPOCHS      = 50
BATCH_SIZE  = 128
LR          = 0.001
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─── Reproducibilidad ─────────────────────────────────────────────────────────
tf.random.set_seed(42)
np.random.seed(42)


def main():
    # 1. Datos
    (x_train, y_train), (x_test, y_test), class_names = load_cifar10()
    print(f"Train: {x_train.shape} | Test: {x_test.shape}")

    # 2. Modelo
    model = build_alexnet(input_shape=(32, 32, 3), num_classes=10)
    model.summary()

    # 3. Compilar
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # 4. Callbacks
    callbacks = [
        ModelCheckpoint(
            filepath=os.path.join(RESULTS_DIR, "best_model.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=1),
    ]

    # 5. Entrenamiento
    history = model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    # 6. Guardar historial
    history_path = os.path.join(RESULTS_DIR, "history.json")
    with open(history_path, "w") as f:
        json.dump(history.history, f, indent=2)
    print(f"\nHistorial guardado en: {history_path}")

    # 7. Evaluación final
    evaluate_and_save(model, x_test, y_test, class_names, RESULTS_DIR)


if __name__ == "__main__":
    main()
