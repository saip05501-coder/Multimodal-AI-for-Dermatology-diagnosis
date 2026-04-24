# src/test.py

import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

from config import CLASSES, IMAGE_SIZE


#lime
from lime_explain import explain_lime

# TEXT MODEL
from text_model_sbert import predict_text






device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- LOAD MODEL (EfficientNet) ----------------
model = models.efficientnet_b0(weights=None)
model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(CLASSES))

model.load_state_dict(torch.load("../models/skin_model.pth", map_location=device))
model = model.to(device)
model.eval()


# ---------------- IMAGE TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])


# ---------------- IMAGE PREDICTION ----------------
def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probs = F.softmax(outputs, dim=1)

        top3_probs, top3_indices = torch.topk(probs, 3)

    results = []
    for i in range(3):
        label = CLASSES[top3_indices[0][i].item()]
        confidence = top3_probs[0][i].item()
        results.append((label, confidence))

    return results


# ---------------- TEST ----------------
if __name__ == "__main__":

    # IMAGE PATH
    img_path = "../data/test/Lichen/vtgo.jpg"

    # USER TEXT INPUT (VERY IMPORTANT)
    input_text = "pimples oily skin inflammation"

    # -------- IMAGE RESULT --------
    image_results = predict_image(img_path)

    print("Top 3 Image Predictions:")
    for i, (label, conf) in enumerate(image_results):
        print(f"{i+1}. {label} - {conf*100:.2f}%")

    # Take top 1
    image_label, image_conf = image_results[0]

    # -------- TEXT RESULT --------
    text_label, text_conf = predict_text(input_text)

    print("\nText Prediction:")
    print(f"{text_label} - {text_conf:.2f}")

    

    # LIME Explanation
print("\nGenerating LIME Explanation...")
explain_lime(img_path)