import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


def evaluate_and_save(model, x_test, y_test, class_names, results_dir="results"):
    """
    Evalúa el modelo, imprime el reporte y guarda:
      - metrics.json          → accuracy, loss y classification report
      - confusion_matrix.png  → matriz de confusión
      - training_curves.png   → curvas (si existe history.json)

    Args:
        model:       Modelo de Keras ya entrenado.
        x_test:      Imágenes de prueba normalizadas.
        y_test:      Etiquetas reales (enteros).
        class_names: Lista de nombres de clases.
        results_dir: Directorio donde se guardan los resultados.
    """
    os.makedirs(results_dir, exist_ok=True)

    # ── 1. Métricas globales ──────────────────────────────────────────────────
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"\n{'='*50}")
    print(f"  Test Loss    : {loss:.4f}")
    print(f"  Test Accuracy: {accuracy*100:.2f}%")
    print(f"{'='*50}\n")

    # ── 2. Predicciones ───────────────────────────────────────────────────────
    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # ── 3. Classification report ──────────────────────────────────────────────
    report = classification_report(
        y_test, y_pred,
        target_names=class_names,
        output_dict=True,
    )
    print(classification_report(y_test, y_pred, target_names=class_names))

    # ── 4. Guardar métricas en JSON ───────────────────────────────────────────
    metrics = {
        "test_loss":     round(float(loss), 4),
        "test_accuracy": round(float(accuracy), 4),
        "classification_report": report,
    }
    metrics_path = os.path.join(results_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Métricas guardadas en: {metrics_path}")

    # ── 5. Matriz de confusión ────────────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=True, cmap="Blues", xticks_rotation=45)
    ax.set_title("Confusion Matrix — AlexNet on CIFAR-10", fontsize=14)
    plt.tight_layout()
    cm_path = os.path.join(results_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Matriz de confusión guardada en: {cm_path}")

    # ── 6. Curvas de entrenamiento (si existe el historial) ───────────────────
    history_path = os.path.join(results_dir, "history.json")
    if os.path.exists(history_path):
        with open(history_path) as f:
            history = json.load(f)
        _plot_training_curves(history, results_dir)


def _plot_training_curves(history: dict, results_dir: str):
    """Guarda la figura con accuracy y loss por época."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history["accuracy"],     label="Train Accuracy")
    axes[0].plot(history["val_accuracy"], label="Val Accuracy")
    axes[0].set_title("Accuracy por época")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history["loss"],     label="Train Loss")
    axes[1].plot(history["val_loss"], label="Val Loss")
    axes[1].set_title("Loss por época")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("AlexNet — Curvas de entrenamiento (CIFAR-10)", fontsize=14)
    plt.tight_layout()
    curves_path = os.path.join(results_dir, "training_curves.png")
    plt.savefig(curves_path, dpi=150)
    plt.close()
    print(f"Curvas de entrenamiento guardadas en: {curves_path}")