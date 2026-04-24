import torch
import shap
import numpy as np
import matplotlib.pyplot as plt
from torchvision import models, transforms
from PIL import Image
from config import CLASSES

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- LOAD MODEL ----------------
model = models.efficientnet_b0(weights=None)
model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(CLASSES))

model.load_state_dict(torch.load("../models/skin_model.pth", map_location=device))
model = model.to(device)
model.eval()


# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


def load_image(path):
    img = Image.open(path).convert("RGB")
    img = transform(img)
    return img.unsqueeze(0)


# ---------------- EXPLAIN FUNCTION ----------------
def explain_image(img_path):

    image = load_image(img_path).to(device)

    # Background (random noise)
    background = torch.randn((5, 3, 224, 224)).to(device)

    # Use GradientExplainer (works better)
    explainer = shap.GradientExplainer(model, background)

    shap_values = explainer.shap_values(image)

    # Convert for plotting
    shap_values = [s.transpose(0, 2, 3, 1) for s in shap_values]
    image_np = image.cpu().numpy().transpose(0, 2, 3, 1)

    shap.image_plot(shap_values, image_np)


# ---------------- TEST ----------------
img_path = "../data/test/Lichen/vtgo.jpg"

explain_image(img_path)