# src/utils.py

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# -----------------------------
# 1. Set Seed (Reproducibility)
# -----------------------------
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


# -----------------------------
# 2. Calculate Accuracy
# -----------------------------
def calculate_accuracy(outputs, labels):
    _, preds = torch.max(outputs, 1)
    correct = (preds == labels).sum().item()
    return correct / len(labels)


# -----------------------------
# 3. Save Model
# -----------------------------
def save_model(model, path):
    torch.save(model.state_dict(), path)


# -----------------------------
# 4. Load Model
# -----------------------------
def load_model(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model


# -----------------------------
# 5. Plot Training Graph
# -----------------------------
def plot_training(history):
    plt.plot(history['loss'], label='Loss')
    plt.plot(history['accuracy'], label='Accuracy')
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.legend()
    plt.title("Training Performance")
    plt.show()


# -----------------------------
# 6. Confusion Matrix
# -----------------------------
def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.show()


# -----------------------------
# 7. Get Predictions (for evaluation)
# -----------------------------
def get_predictions(model, loader, device):
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)

            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    return all_preds, all_labels

