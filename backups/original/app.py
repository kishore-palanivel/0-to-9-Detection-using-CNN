import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import cv2
import numpy as np

# ==========================================
# CNN MODEL
# ==========================================

class DigitCNN(nn.Module):

    def __init__(self):
        super(DigitCNN, self).__init__()

        self.conv_layers = nn.Sequential(

            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc_layers = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(256, 10)
        )

    def forward(self, x):

        x = self.conv_layers(x)
        x = self.fc_layers(x)

        return x


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = DigitCNN()

    model.load_state_dict(
        torch.load(
            "digit_cnn.pth",
            map_location=torch.device("cpu")
        )
    )

    model.eval()

    return model


model = load_model()


# ==========================================
# IMAGE TRANSFORM
# ==========================================

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Digit Recognition",
    page_icon="🔢",
    layout="wide"
)

# ==========================================
# UI
# ==========================================

st.title("🔢 Handwritten Digit Recognition")

st.markdown("""
Upload an image containing a handwritten digit (0-9).

### Instructions:
1. Write a digit on white paper.
2. Take a clear photo.
3. Upload the image.
4. The AI model will predict the digit.
""")

# ==========================================
# FILE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Choose an image from your Downloads folder",
    type=["jpg", "jpeg", "png"]
)

# ==========================================
# PROCESS IMAGE
# ==========================================

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(
            image,
            use_container_width=True
        )

    # Convert image to numpy array
    image_np = np.array(image)

    # Convert RGB to Grayscale
    gray = cv2.cvtColor(
        image_np,
        cv2.COLOR_RGB2GRAY
    )

    # Binary threshold
    _, thresh = cv2.threshold(
        gray,
        127,
        255,
        cv2.THRESH_BINARY_INV
    )

    processed_image = Image.fromarray(thresh)

    with col2:
        st.subheader("Processed Image")
        st.image(
            processed_image,
            use_container_width=True
        )

    # ======================================
    # PREPARE IMAGE FOR MODEL
    # ======================================

    img_tensor = transform(processed_image)

    img_tensor = img_tensor.unsqueeze(0)

    # ======================================
    # PREDICTION
    # ======================================

    with torch.no_grad():

        outputs = model(img_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        prediction = torch.argmax(
            probabilities,
            dim=1
        ).item()

        confidence = (
            probabilities[0][prediction].item()
            * 100
        )

    # ======================================
    # RESULTS
    # ======================================

    st.markdown("---")

    st.success(
        f"✅ Predicted Digit: {prediction}"
    )

    st.info(
        f"🎯 Confidence: {confidence:.2f}%"
    )

    # ======================================
    # PROBABILITY TABLE
    # ======================================

    st.subheader("Digit Probabilities")

    prob_array = probabilities.squeeze().numpy()

    chart_data = {
        str(i): float(prob_array[i])
        for i in range(10)
    }

    st.bar_chart(chart_data)

    st.subheader("Detailed Probabilities")

    for i in range(10):
        st.write(
            f"Digit {i}: {prob_array[i]*100:.2f}%"
        )

else:
    st.warning(
        "Please upload an image to start prediction."
    )