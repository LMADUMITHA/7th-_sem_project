

import torch
import torch.nn.functional as F
from model import create_model
from torchvision import transforms
from PIL import Image
import argparse
import os

# -----------------------------
# Prediction function
# -----------------------------
def predict(model, image_path, device):
    if not os.path.exists(image_path):
        print(f"File not found: {image_path}")
        return None, None

    model.eval()
    image = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    image_tensor = transform(image).unsqueeze(0).to(device)  # [1, C, H, W]

    with torch.no_grad():
        output = model(image_tensor)
        probs = F.softmax(output, dim=1)

        # --- Top-2 predictions ---
        top2_conf, top2_idx = torch.topk(probs, 2)
        classes = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]
        print("Top-2 predictions:")
        for i in range(2):
            print(f"{classes[top2_idx[0][i]]}: {top2_conf[0][i]*100:.2f}%")
        # -------------------------

        # Main prediction
        confidence, predicted_class = torch.max(probs, 1)

    predicted_label = classes[predicted_class.item()]
    confidence_value = confidence.item() * 100

    print(f"Predicted class: {predicted_label}")
    print(f"Confidence: {confidence_value:.2f}%")

    return predicted_label, confidence_value   # ✅ Return values for app.py

# -----------------------------
# Main for command-line usage
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", type=str, required=True, help="Path to the MRI image")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(num_classes=4)
    model_path = os.path.join("models", "alzheimer_model.pth")
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Trained model loaded successfully!")
    else:
        print(f"Model file not found at {model_path}")
        exit(1)
    model = model.to(device)

    predict(model, args.image_path, device)

