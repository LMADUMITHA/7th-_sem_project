# evaluate_model.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import os

from model import create_model  # import your resnet50 model

# -----------------------------
# Paths
# -----------------------------
test_dir = r"dataset/Alzheimer_s Dataset/test"  # ✅ your dataset path
model_path = os.path.join("models", "alzheimer_model.pth")

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# -----------------------------
# Data Transform
# -----------------------------
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -----------------------------
# Dataset & Loader
# -----------------------------
test_dataset = datasets.ImageFolder(test_dir, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

class_names = test_dataset.classes
print("Classes:", class_names)

# -----------------------------
# Load Model
# -----------------------------
model = create_model(num_classes=len(class_names))
if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location=device))
    print("✅ Trained model loaded successfully!")
else:
    raise FileNotFoundError(f"❌ Model file not found at {model_path}")
model = model.to(device)
model.eval()

# -----------------------------
# Evaluation
# -----------------------------
y_true, y_pred = [], []
correct, total = 0, 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        y_true.extend(labels.cpu().numpy())
        y_pred.extend(predicted.cpu().numpy())

# -----------------------------
# Results
# -----------------------------
accuracy = 100 * correct / total
print(f"\n🎯 Test Accuracy: {accuracy:.2f}%")

# Per-class accuracy
print("\n📊 Per-class accuracy:")
class_correct = [0] * len(class_names)
class_total = [0] * len(class_names)

for i in range(len(y_true)):
    label = y_true[i]
    pred = y_pred[i]
    if label == pred:
        class_correct[label] += 1
    class_total[label] += 1

for i in range(len(class_names)):
    acc = 100 * class_correct[i] / class_total[i] if class_total[i] > 0 else 0
    print(f"{class_names[i]}: {acc:.2f}%")

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()

# Classification Report
print("\n📋 Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))
