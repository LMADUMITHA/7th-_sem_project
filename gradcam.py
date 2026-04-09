


import torch
import matplotlib.pyplot as plt
import numpy as np
import cv2
from torchcam.methods import SmoothGradCAMpp
from torchvision import transforms
from PIL import Image
import os
import streamlit as st  # for Streamlit display

# -----------------------------
# Batch Grad-CAM (optional, for notebooks/scripts)
# -----------------------------
def generate_gradcam(model, data_loader, device, num_images=10, target_layer='layer4'):
    cam_extractor = SmoothGradCAMpp(model, target_layer=target_layer)
    model.eval()
    count = 0

    for images, labels in data_loader:
        for i in range(images.size(0)):
            if count >= num_images:
                return
            image = images[i].unsqueeze(0).to(device)
            label = labels[i].item()

            out = model(image)
            cam = cam_extractor(out.squeeze(0).argmax().item(), out)

            # Convert tensor to numpy image
            img = image.squeeze(0).cpu().permute(1, 2, 0).numpy()
            img = (img - img.min()) / (img.max() - img.min())

            # Process CAM
            heatmap = cam[0].squeeze().cpu().numpy()
            heatmap = cv2.resize(heatmap, (224, 224))
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())

            # Streamlit-friendly display
            fig, ax = plt.subplots()
            ax.imshow(img)
            ax.imshow(heatmap, cmap='jet', alpha=0.5)
            ax.set_title(f"True: {label}")
            ax.axis('off')
            st.pyplot(fig)
            plt.close(fig)

            count += 1

# -----------------------------
# Single-image Grad-CAM (Streamlit-friendly)
# -----------------------------
def generate_gradcam_single(model, image_path, device, target_layer='layer4', output_path=None, return_fig=False):
    """
    Generate Grad-CAM for a single image.
    
    Parameters:
    - model: torch model
    - image_path: path to the input image or PIL Image
    - device: cpu or cuda
    - target_layer: layer to target for Grad-CAM
    - output_path: optional path to save the Grad-CAM image
    - return_fig: if True, return matplotlib figure for Streamlit display
    """
    # Load and preprocess image
    if isinstance(image_path, Image.Image):
        img = image_path.convert('RGB')
    else:
        img = Image.open(image_path).convert('RGB')

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    input_tensor = transform(img).unsqueeze(0).to(device)  # [1, C, H, W]

    # Initialize Grad-CAM
    cam_extractor = SmoothGradCAMpp(model, target_layer=target_layer)

    # Forward pass
    model.eval()
    output = model(input_tensor)
    pred_class = output.argmax(dim=1).item()

    # Generate CAM
    activation_map = cam_extractor(pred_class, output)
    heatmap = activation_map[0].squeeze().cpu().detach().numpy()
    heatmap = cv2.resize(heatmap, (224, 224))
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())

    # Plot result
    fig, ax = plt.subplots()
    ax.imshow(img)
    ax.imshow(heatmap, cmap='jet', alpha=0.5)
    ax.axis('off')
    ax.set_title(f'Predicted class: {pred_class}')

    # Save if needed
    if output_path:
        dir_name = os.path.dirname(output_path)
        if dir_name != "":
            os.makedirs(dir_name, exist_ok=True)
        fig.savefig(output_path, bbox_inches='tight')
        plt.close(fig)
        print(f"✅ Grad-CAM saved at: {output_path}")
    
    if return_fig:
        return fig
    else:
        # Streamlit-friendly display
        st.pyplot(fig)
        plt.close(fig)
