Deepfake Detection with LLM Explanations

A Flask web app that checks whether a face image is real or manipulated, shows where the model looked, and explains the result in plain language using a vision LLM.

How it works
Face detection: MTCNN finds and crops the face.
Classification: an ensemble averages the outputs of EfficientNet-B0, DeiT-Tiny and Haar-wavelet Xception.
Heatmap: Grad-CAM highlights the regions that influenced the prediction.
Explanation: Llama 4 Scout (through the Groq API) receives the face and heatmap and returns a three-sentence explanation.

Classes: Deepfakes, Face2Face, FaceShifter, FaceSwap, NeuralTextures, Original

Results

Accuracy on 4,492 held-out test images (FaceForensics++ C32 cropped frames):

Model	Accuracy
Ensemble	95.30%
EfficientNet-B0	93.57%
DeiT-Tiny	91.99%
Haar-Xception	91.83%

Known limitation: accuracy drops to about 52% under simulated heavy JPEG compression (C40). Improving this is the main next step.

Project structure
app.py
requirements.txt
ModelTrain&Comparisons.ipynb
utils/       inference.py, preprocessing.py, gradcam.py, gemini_explainer.py
models/      efficientnet_b0_trained.pth, deit_tiny_trained.pth, haar_xception_trained.pth
templates/   index.html
static/js/   main.js
Run it locally
bash
git clone https://github.com/bhavana-152005/deepfake-detection.git
cd deepfake-detection
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key_here" > .env
python app.py

Open http://localhost:5000 and upload an image containing a face. Without a Groq key, predictions still work but the explanation is skipped.

Tech stack

Python, PyTorch, timm, Flask, Groq API (Llama 4 Scout), OpenCV
