import torch
import numpy as np
from torchvision import transforms, models
from PIL import Image
from lime import lime_image
from skimage.segmentation import mark_boundaries
import matplotlib.pyplot as plt
from config import CLASSES

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- MODEL ----------------
model = models.efficientnet_b0(weights=None)
model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(CLASSES))
model.load_state_dict(torch.load("../models/skin_model.pth", map_location=device))
model.to(device)
model.eval()

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ---------------- LIME PREDICT FUNCTION ----------------
def batch_predict(images):
    batch = torch.stack([
        transform(Image.fromarray(img)).to(device)
        for img in images
    ])

    with torch.no_grad():
        outputs = model(batch)
        probs = torch.nn.functional.softmax(outputs, dim=1)

    return probs.cpu().numpy()


# ---------------- NLP EXPLANATION FUNCTION ----------------
def generate_nlp_explanation(explanation, class_name):
    regions = explanation.local_exp[explanation.top_labels[0]]

    positive = [r for r, w in regions if w > 0][:3]
    negative = [r for r, w in regions if w < 0][:2]

    text = f"The model predicts {class_name} by focusing on important regions of the image. "

    if positive:
        text += f"Regions {', '.join(map(str, positive))} strongly support the prediction, indicating presence of disease-related visual patterns. "

    if negative:
        text += f"Regions {', '.join(map(str, negative))} contain features less consistent with the condition. "

    text += "Overall, the decision is driven by the positively contributing regions."

    return text


# ---------------- MAIN EXPLAIN FUNCTION ----------------
def explain_lime(img_path):
    image = Image.open(img_path).convert("RGB")
    image_np = np.array(image)

    explainer = lime_image.LimeImageExplainer()

    explanation = explainer.explain_instance(
        image_np,
        batch_predict,
        top_labels=3,
        hide_color=0,
        num_samples=1000
    )

    print("\nLIME Explanation (Top Regions):")

    for label in explanation.top_labels:
        print(f"\nClass: {CLASSES[label]}")
        weights = explanation.local_exp[label][:5]

        for seg, weight in weights:
            print(f"  Region {seg} → Importance: {weight:.4f}")

    # ---------------- NLP OUTPUT ----------------
    class_name = CLASSES[explanation.top_labels[0]]
    nlp_text = generate_nlp_explanation(explanation, class_name)

    print("\n🧠 NLP Explanation:")
    print(nlp_text)

    # ---------------- VISUALIZATION ----------------
    temp, mask = explanation.get_image_and_mask(
        explanation.top_labels[0],
        positive_only=True,
        num_features=5,
        hide_rest=False
    )

    plt.imshow(mark_boundaries(temp / 255.0, mask))
    plt.title("LIME Explanation")
    plt.axis("off")
    plt.show()