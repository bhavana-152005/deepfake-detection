from flask import Flask, render_template, request, jsonify
import os
import torch
import uuid
from dotenv import load_dotenv

from utils.inference import load_models, run_inference
from utils.gemini_explainer import explain_prediction

# Load Environment Variables
load_dotenv()

app = Flask(__name__)

# Directory Setup
UPLOAD_DIR = "static/uploads"
FACE_DIR = "static/faces"
GRADCAM_DIR = "static/gradcam"

for d in [UPLOAD_DIR, FACE_DIR, GRADCAM_DIR]:
    os.makedirs(d, exist_ok=True)

# Device and Model Loading
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
models = load_models("models", DEVICE)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    unique_name = f"{uuid.uuid4()}{os.path.splitext(file.filename)[1]}"
    original_path = os.path.join(UPLOAD_DIR, unique_name)
    file.save(original_path)

    try:
        # Inference returns predictions and PIL objects
        pred_label, binary_result, confidence, face_pil, gradcam_pil = run_inference(
            original_path, models, DEVICE
        )

        # Save for UI
        face_out = os.path.join(FACE_DIR, f"face_{unique_name}")
        grad_out = os.path.join(GRADCAM_DIR, f"gradcam_{unique_name}")
        face_pil.save(face_out)
        gradcam_pil.save(grad_out)

        # Gemini Analysis
        explanation = explain_prediction(
            face_pil=face_pil,
            gradcam_pil=gradcam_pil,
            predicted_class=pred_label,
            binary_result=binary_result
        )

        return jsonify({
            "prediction": binary_result,
            "class": pred_label,
            "confidence": float(confidence),
            "original_image": f"/{original_path}",
            "face_image": f"/{face_out}",
            "gradcam_image": f"/{grad_out}",
            "explanation": explanation
        })

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500
if __name__ == "__main__":
    # Disable threading to avoid CUDA initialization issues in some environments
    app.run(debug=True, threaded=False)