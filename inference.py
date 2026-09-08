import torch
import timm
import torch.nn as nn
from PIL import Image
import numpy as np
from torchvision import transforms
from facenet_pytorch import MTCNN
from pytorch_wavelets import DWTForward
from utils.gradcam import generate_ensemble_gradcam

# ============================================================
# CONSTANTS
# ============================================================
CLASS_NAMES = ["Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures", "Original"]
NUM_CLASSES = len(CLASS_NAMES)

# Global detector instance to prevent memory leaks
MTCNN_INSTANCE = None

def get_mtcnn(device):
    global MTCNN_INSTANCE
    if MTCNN_INSTANCE is None:
        MTCNN_INSTANCE = MTCNN(image_size=224, margin=20, post_process=False, device=device)
    return MTCNN_INSTANCE

# ============================================================
# MODEL CLASSES
# ============================================================
class HaarWaveletTransform(nn.Module):
    def __init__(self):
        super().__init__()
        self.dwt = DWTForward(J=1, wave="haar", mode="zero")

    def forward(self, x):
        Yl, Yh = self.dwt(x)
        hf = Yh[0].reshape(Yh[0].size(0), -1, Yh[0].size(3), Yh[0].size(4))
        return torch.cat([Yl, hf], dim=1)

class HaarXceptionModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.haar = HaarWaveletTransform()
        self.model = timm.create_model("xception", pretrained=False, in_chans=12, num_classes=num_classes)

    def forward(self, x):
        return self.model(self.haar(x))

class EnsembleModel(nn.Module):
    def __init__(self, m1, m2, m3):
        super().__init__()
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3

    def forward(self, x):
        return (self.m1(x) + self.m2(x) + self.m3(x)) / 3.0

# ============================================================
# LOAD MODELS (FIXED)
# ============================================================
def load_models(model_dir: str, device: torch.device):
    print(f"Loading models from {model_dir}...")

    # 1. EfficientNet
    eff = timm.create_model("efficientnet_b0", pretrained=False, num_classes=NUM_CLASSES)
    eff.load_state_dict(torch.load(f"{model_dir}/efficientnet_b0_trained.pth", map_location=device))
    eff.to(device).eval()

    # 2. ViT
    vit = timm.create_model("deit_tiny_patch16_224", pretrained=False, num_classes=NUM_CLASSES)
    vit.load_state_dict(torch.load(f"{model_dir}/deit_tiny_trained.pth", map_location=device))
    vit.to(device).eval()

    # 3. Haar Xception
    haar = HaarXceptionModel(NUM_CLASSES)
    haar.load_state_dict(torch.load(f"{model_dir}/haar_xception_trained.pth", map_location=device))
    haar.to(device).eval()

    # 4. Ensemble
    ensemble = EnsembleModel(eff, vit, haar).to(device).eval()

    # This is the dictionary that was missing!
    models_dict = {
        "efficientnet": eff,
        "vit": vit,
        "haar": haar,
        "ensemble": ensemble
    }

    return models_dict

# ============================================================
# RUN INFERENCE
# ============================================================
def run_inference(image_path: str, models: dict, device: torch.device):
    img = Image.open(image_path).convert("RGB")
    mtcnn = get_mtcnn(device)

    # Detect face
    face_tensor = mtcnn(img)
    if face_tensor is None:
        raise ValueError("❌ No face detected")

    # Prepare for Model (Inference context)
    input_tensor = face_tensor.float() / 255.0
    norm_transform = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    input_batch = norm_transform(input_tensor).unsqueeze(0).to(device)

    # Forward pass
    with torch.no_grad():
        logits = models["ensemble"](input_batch)
        probs = torch.softmax(logits, dim=1)

    pred_idx = int(torch.argmax(probs, dim=1))
    confidence = float(probs[0, pred_idx])
    pred_label = CLASS_NAMES[pred_idx]
    binary_result = "REAL" if pred_label == "Original" else "FAKE"

    # Prepare visual for UI (Clean face, not normalized)
    face_pil = transforms.ToPILImage()(input_tensor)

    # Generate Grad-CAM (Requires grad, so outside no_grad)
    gradcam_pil = generate_ensemble_gradcam(input_batch, models, pred_idx, device)

    return pred_label, binary_result, confidence, face_pil, gradcam_pil