# gradcam_inference.py
from gradcam import generate_gradcam_single
from model import create_model
import torch

# -----------------------------
# Device setup
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Load model
# -----------------------------
model = create_model(num_classes=4)
model.load_state_dict(torch.load("models/alzheimer_model.pth", map_location=device))
model = model.to(device)
model.eval()

# -----------------------------
# Single image path
# -----------------------------
image_path = "C:/Users/madum/OneDrive/Desktop/sample/22 (13).jpg"

# -----------------------------
# Generate Grad-CAM for single image
# -----------------------------
generate_gradcam_single(model, image_path, device)
