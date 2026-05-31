import pickle
import time
import matplotlib.pyplot as plt
import numpy as np
import os

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score, roc_curve
)
from sklearn.model_selection import train_test_split

from src.config import TEST_SIZE, RANDOM_STATE, MODEL_PATH
from src.data_loader import load_dataset


def evaluate():
   
    # SETUP
   
    os.makedirs("outputs", exist_ok=True)

    print("📊 Loading dataset...")
    X, y = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )

    print("📦 Loading model...")
    model = pickle.load(open(MODEL_PATH, "rb"))

   
    # PROBABILITIES
   
    y_prob = model.predict_proba(X_test)[:, 1]

    # 🔥 THRESHOLD
    threshold = 0.25
    y_pred = (y_prob >= threshold).astype(int)

   
    # INFERENCE TIME
   
    start = time.time()
    _ = model.predict(X_test)
    inference_time = (time.time() - start) / len(X_test)

   
    # METRICS
   
    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    cm = confusion_matrix(y_test, y_pred)
    class_acc = cm.diagonal() / cm.sum(axis=1)

   
    # PRINT RESULTS
   
    print("\n===== MODEL PERFORMANCE =====")
    print(f"Threshold Used: {threshold}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall (Sensitivity): {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Inference Time per sample: {inference_time:.6f} sec")

    print("\nConfusion Matrix:\n", cm)
    print("\nPer-class Accuracy:\n", class_acc)

   
    # SAVE METRICS
   
    with open("outputs/metrics.txt", "w") as f:
        f.write("===== MODEL PERFORMANCE =====\n")
        f.write(f"Threshold Used: {threshold}\n")
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall (Sensitivity): {recall:.4f}\n")
        f.write(f"F1 Score: {f1:.4f}\n")
        f.write(f"ROC-AUC: {roc_auc:.4f}\n")
        f.write(f"Inference Time per sample: {inference_time:.6f} sec\n\n")

        f.write("Confusion Matrix:\n")
        f.write(str(cm) + "\n\n")

        f.write("Per-class Accuracy:\n")
        f.write(str(class_acc) + "\n")

    print("📄 Metrics saved to outputs/metrics.txt")

   
    # ROC CURVE
   
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    plt.figure()
    plt.plot(fpr, tpr, label=f"Model (AUC = {roc_auc:.2f})", linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()

    plt.show(block=False)
    plt.pause(3)

    plt.savefig("outputs/roc_curve.png")
    plt.close()

   
    # CONFUSION MATRIX
   
    plt.figure()
    plt.imshow(cm, cmap="Blues")

    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.show(block=False)
    plt.pause(3)

    plt.savefig("outputs/confusion_matrix.png")
    plt.close()

    print("📊 Plots saved in outputs/ folder")


if __name__ == "__main__":
    evaluate()