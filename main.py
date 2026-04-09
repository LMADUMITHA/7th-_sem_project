# main.py
import os
import torch
from data_loader import get_data_loaders
from model import create_model
from inference import run_inference
from gradcam import generate_gradcam

# Paths
DATASET_PATH = os.path.join("dataset", "Alzheimer_s Dataset")
MODEL_PATH = os.path.join("models", "alzheimer_model.pth")

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# DataLoaders
train_loader, val_loader, test_loader = get_data_loaders(DATASET_PATH, batch_size=32)

# Load Model
model = create_model(num_classes=4)
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print("Trained model loaded successfully!")
else:
    print(f"Model file not found at {MODEL_PATH}. You need to train the model first.")

model = model.to(device)
model.eval()

# Run inference
run_inference(model, test_loader, device)

# Generate Grad-CAM
generate_gradcam(model, test_loader, device, num_images=10)
