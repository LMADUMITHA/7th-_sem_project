# predict_and_gradcam.py
import os
import torch
from model import create_model
from inference import predict
from gradcam import generate_gradcam_single  # make sure this function exists in gradcam.py

# -----------------------------
# Paths
# -----------------------------
MODEL_PATH = os.path.join("models", "alzheimer_model.pth")
GRADCAM_OUTPUT_DIR = "gradcam_outputs"
os.makedirs(GRADCAM_OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Device setup
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# -----------------------------
# Load model
# -----------------------------
model = create_model(num_classes=4)
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print("Trained model loaded successfully!")
else:
    print(f"Model file not found at {MODEL_PATH}")
    exit(1)
model = model.to(device)
model.eval()

# -----------------------------
# Input image
# -----------------------------
image_path = input("Enter full path to the image: ").strip()
if not os.path.exists(image_path):
    print(f"File not found: {image_path}")
    exit(1)

# -----------------------------
# Prediction
# -----------------------------
predict(model, image_path, device)

# -----------------------------
# Grad-CAM
# -----------------------------
output_path = os.path.join(GRADCAM_OUTPUT_DIR, os.path.basename(image_path))
generate_gradcam_single(model, image_path, device, save_path=output_path)
print(f"Grad-CAM heatmap saved at: {output_path}")
