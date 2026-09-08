import torch
from torchvision import transforms
from facenet_pytorch import MTCNN
from PIL import Image

def get_face_detector(device):
    """Factory to ensure MTCNN is configured consistently."""
    return MTCNN(
        image_size=224,
        margin=20,
        select_largest=True,
        post_process=False, # Returns 0-255 pixels for better human viewing
        device=device
    )

def preprocess_image(img_path, device, detector=None):
    if detector is None:
        detector = get_face_detector(device)

    img = Image.open(img_path).convert("RGB")
    face = detector(img)

    if face is None:
        raise ValueError("No face detected in the image.")

    # Convert to 0-1 range
    face_raw = face.float() / 255.0

    # Apply ImageNet normalization (Matching your training)
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    face_tensor = normalize(face_raw).unsqueeze(0).to(device)

    # Return the clean (un-normalized) face for UI/Gemini
    face_pil = transforms.ToPILImage()(face_raw)

    return face_tensor, face_pil