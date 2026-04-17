import streamlit as st
from PIL import Image
import torch
import numpy as np
import time
import matplotlib.pyplot as plt
from transformers import pipeline

# Grad-CAM imports
from torchvision import models, transforms
import cv2

# -------------------------
# Page Config
# -------------------------
st.set_page_config(page_title="AI Image Recognition System", layout="centered")

st.markdown(
    "<h1 style='text-align:center; color:#4A90E2;'>🧠 AI Image Recognition System</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center; font-size:18px;'>Upload an image and get AI predictions with visual explanation (Grad-CAM)</p>",
    unsafe_allow_html=True
)

# -------------------------
# Load Hugging Face Model
# -------------------------
@st.cache_resource
def load_model():
    return pipeline("image-classification")

model = load_model()

# -------------------------
# Load CNN for Grad-CAM
# -------------------------
@st.cache_resource
def load_cnn():
    cnn = models.resnet50(pretrained=True)
    cnn.eval()
    return cnn

cnn_model = load_cnn()

# -------------------------
# Image Transform
# -------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -------------------------
# Session State
# -------------------------
if "image" not in st.session_state:
    st.session_state.image = None

if "result" not in st.session_state:
    st.session_state.result = None

if "time" not in st.session_state:
    st.session_state.time = None

# -------------------------
# Upload Image
# -------------------------
uploaded_file = st.file_uploader("📤 Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.session_state.image = image
    st.image(image, caption="Uploaded Image", use_column_width=True)

# -------------------------
# Buttons
# -------------------------
col1, col2 = st.columns(2)
predict_btn = col1.button("🔍 Predict")
reset_btn = col2.button("♻ Reset")

# Reset
if reset_btn:
    st.session_state.image = None
    st.session_state.result = None
    st.session_state.time = None
    st.rerun()

# -------------------------
# Grad-CAM Function
# -------------------------
def generate_gradcam(image, model):

    img_tensor = transform(image).unsqueeze(0)

    # Hook
    gradients = []
    activations = []

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    def forward_hook(module, input, output):
        activations.append(output)

    target_layer = model.layer4[-1]
    target_layer.register_forward_hook(forward_hook)
    target_layer.register_backward_hook(backward_hook)

    output = model(img_tensor)
    pred_class = output.argmax()

    model.zero_grad()
    output[0, pred_class].backward()

    grads = gradients[0].detach()
    acts = activations[0].detach()

    weights = grads.mean(dim=[2, 3], keepdim=True)
    cam = (weights * acts).sum(dim=1).squeeze()

    cam = torch.relu(cam)
    cam = cam / cam.max()

    cam = cam.numpy()
    cam = cv2.resize(cam, (224, 224))

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)

    img_np = np.array(image.resize((224, 224)))
    overlay = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)

    return overlay

# -------------------------
# Prediction Logic
# -------------------------
if predict_btn and st.session_state.image:

    with st.spinner("⏳ Processing... Please wait"):
        start = time.time()

        results = model(st.session_state.image, top_k=3)
        gradcam_img = generate_gradcam(st.session_state.image, cnn_model)

        end = time.time()

    st.session_state.result = results
    st.session_state.gradcam = gradcam_img
    st.session_state.time = round(end - start, 2)

# -------------------------
# Output Section
# -------------------------
if st.session_state.result:

    st.markdown("---")
    st.markdown("## 📊 Prediction Results")

    for res in st.session_state.result:
        st.markdown(
            f"<p style='font-size:22px;'><b>{res['label']}</b>: "
            f"<span style='color:green'>{res['score']:.2%}</span></p>",
            unsafe_allow_html=True
        )
        st.progress(res['score'])

    # Prediction Time (WHITE TEXT FIXED)
    st.markdown(
        f"""
        <div style="background:#0f172a;padding:20px;border-radius:10px;text-align:center;">
            <h3 style="color:white;">⏱ Prediction Time</h3>
            <h2 style="color:white;">{st.session_state.time} sec</h2>
        </div>
        """,
        unsafe_allow_html=True
    )

    # -------------------------
    # Grad-CAM Visualization
    # -------------------------
    st.markdown("---")
    st.markdown("## Model Attention (Grad-CAM)")

    st.image(
        st.session_state.gradcam,
        caption="Important regions used by model",
        use_column_width=True
    )