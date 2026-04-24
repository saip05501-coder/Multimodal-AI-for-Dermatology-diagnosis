import torch
import cv2
import numpy as np
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
from config import CLASSES

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Load model
# -----------------------------
model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(torch.load("../models/skin_model.pth", map_location=device))
model = model.to(device)
model.eval()

# -----------------------------
# Image transform
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# -----------------------------
# Load image
# -----------------------------
def load_image(img_path):
    img = Image.open(img_path).convert("RGB")
    img = transform(img)
    return img.unsqueeze(0)

# -----------------------------
# Grad-CAM class
# -----------------------------
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

        self.gradients = None
        self.activations = None

        # Hook for gradients
        target_layer.register_backward_hook(self.save_gradient)

        # Hook for activations
        target_layer.register_forward_hook(self.save_activation)

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def save_activation(self, module, input, output):
        self.activations = output

    def generate(self, input_image, class_idx):
        output = self.model(input_image)

        self.model.zero_grad()
        loss = output[0, class_idx]
        loss.backward()

        gradients = self.gradients[0].cpu().data.numpy()
        activations = self.activations[0].cpu().data.numpy()

        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)

        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (224, 224))
        cam = cam - np.min(cam)
        cam = cam / np.max(cam)

        return cam

# -----------------------------
# Main function
# -----------------------------
def run_gradcam(img_path):
    image = load_image(img_path).to(device)

    # Prediction
    outputs = model(image)
    probs = torch.nn.functional.softmax(outputs, dim=1)

    confidence, pred_class = torch.max(probs, 1)
    class_idx = pred_class.item()

    print(f"Prediction: {CLASSES[class_idx]}")
    print(f"Confidence: {confidence.item()*100:.2f}%")

    # Grad-CAM
    gradcam = GradCAM(model, model.layer4)
    cam = gradcam.generate(image, class_idx)

    # Load original image
    original = cv2.imread(img_path)
    original = cv2.resize(original, (224, 224))

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    superimposed = heatmap * 0.4 + original

    # Show
    plt.imshow(cv2.cvtColor(superimposed.astype(np.uint8), cv2.COLOR_BGR2RGB))
    plt.title("Grad-CAM Explanation")
    plt.axis('off')
    plt.show()

    # Save image
    cv2.imwrite("../models/gradcam_output.jpg", superimposed)
    print("Saved Grad-CAM image in models folder")

# -----------------------------
# TEST IMAGE
# -----------------------------
img_path = "../data/test/Acne/acne-cystic-122.jpeg"

run_gradcam(img_path)