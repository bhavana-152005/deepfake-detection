import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image

def generate_ensemble_gradcam(input_tensor, models, target_class, device):
    ensemble = models["ensemble"]
    eff_model = models["efficientnet"]

    # Enable gradients for this specific operation
    input_tensor.requires_grad = True

    activations = []
    gradients = []

    def forward_hook(module, inp, out): activations.append(out)
    def backward_hook(module, grad_in, grad_out): gradients.append(grad_out[0])

    # Target the last conv layer of the primary feature extractor
    target_layer = eff_model.conv_head
    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)

    # Backprop through the average logit
    logits = ensemble(input_tensor)
    score = logits[:, target_class]
    ensemble.zero_grad()
    score.backward()

    fh.remove()
    bh.remove()

    # Calculate Map
    grads = gradients[0].detach()
    acts = activations[0].detach()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * acts).sum(dim=1)).squeeze().cpu().numpy()

    cam = cv2.resize(cam, (224, 224))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    # Heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Clean Background (De-normalize)
    img = input_tensor.squeeze().detach().cpu()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = (img * std + mean).permute(1, 2, 0).numpy()
    img = np.uint8(np.clip(img * 255, 0, 255))

    overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
    return Image.fromarray(overlay)