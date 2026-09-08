# Capstone Project — Review 1

---

## Recap of Capstone Project Introduction (Review-2)

- Project goal: Build a robust, interpretable deepfake detection system with a web interface for real-time media upload and visualization.
- Motivations: increasing prevalence of manipulated imagery across faces and diverse object categories; the need for detectors resilient to compression and quality degradation; and the importance of human-understandable explanations.
- Scope: detection across face datasets and general object categories, with explainability and a user-friendly front end.

---

## Problem Statement

Detect manipulated images and provide interpretable explanations for predictions. The detector must generalize beyond facial manipulations to other object types and be robust to common image degradations (compression, resizing, etc.). The system should present both visual highlights of suspicious regions and concise text explanations.

---

## Objectives and Project Workflow

**Overall Objectives**

- To develop a deepfake detection model with strong generalization ability, capable of identifying forgeries not only in face datasets but also across real-world objects and diverse categories.

- To ensure robustness against compression and quality loss, enabling reliable detection even when images are shared in compressed formats.

- To enhance interpretability by providing text-based explanations alongside visual cues, helping users understand why an image is classified as fake and which regions are suspicious.

- To design and implement a user-friendly web-based interface, allowing easy upload of media, real-time detection, and effective visualization of manipulated regions.

**Project Workflow (4 Phases)**

Phase 1 — Data & Preprocessing
- Collect and curate multi-domain datasets (face manipulations and object-level manipulations; include cross-dataset evaluation sets).
- Implement preprocessing pipeline: face alignment (where relevant), normalization, multiple resizing strategies, and compression augmentation (simulate JPEG at multiple quality levels).
- Produce train/val/test splits for both in-domain and cross-domain generalization experiments.

Phase 2 — Model Design & Interpretability
- Base architectures: fine-tune lightweight classifiers (e.g., DeiT-tiny, EfficientNet-B0) and forgery-specific networks (e.g., Haar-Xception style). Ensemble or multi-head design considered to improve robustness.
- Interpretability modules: integrate Grad-CAM style visual saliency and the `gemini_explainer` component to generate text-based explanations describing suspicious cues (color shifts, texture inconsistencies, boundary artifacts).
- Design loss terms and auxiliary tasks (e.g., localization supervision when masks available) to improve region-level detection.

Phase 3 — Robust Training & Evaluation
- Training strategies: heavy augmentation (compression, noise, blurring), MixUp/CutMix, and domain generalization techniques (style augmentations, domain adversarial loss if needed).
- Evaluate across: accuracy, ROC-AUC, precision/recall, F1, and specialized robustness tests (performance vs JPEG quality, resizing, and cross-dataset transfer).
- Perform ablation studies to measure contributions of interpretability and robustness components.

Phase 4 — Deployment & Interface
- Backend: Flask app (`app.py`) exposing inference endpoints using saved model weights.
- Frontend: simple web UI for image upload, prediction, and visualization (`templates/index.html`, `static/` resources).
- Integrate visualization outputs (Grad-CAM heatmaps) and textual explanations into the UI; support download of result artifacts.

---

## Feedback from Guide / Reviewers (Review–2)

> (Feedback namespace — reserved for reviewer comments and actions taken)


---

## Methodology / Algorithms (Detailed)

1. Data Strategy
- Use a combination of face forgery datasets and object manipulation datasets. Create compressed variants at several JPEG quality factors to simulate real-world sharing.
- Balanced sampling to avoid bias toward any single domain; use cross-dataset validation for generalization metrics.

2. Model Architectures
- Backbone options: transformer-based `DeiT-tiny` for global context, `EfficientNet-B0` for efficient feature extraction, and a Haar-inspired CNN (`haar_xception`) for texture/artifact sensitivity. Final inference can use a weighted ensemble of these models.
- Multi-task heads: classification head for fake/real, and localization head that predicts coarse manipulation masks when training masks are available.

3. Training Procedures
- Losses: classification cross-entropy; auxiliary localization loss (binary cross-entropy / Dice) when masks exist; optional domain-adversarial loss for domain generalization.
- Regularization: weight decay, label smoothing, and image-level augmentations (compression, blur, color jitter). Use curriculum of compression severities during training.
- Optimization: AdamW with cosine annealing scheduler; early stopping on validation AUC.

4. Robustness Techniques
- JPEG compression augmentation at random quality factors per batch.
- MixUp/CutMix to reduce reliance on localized cues and improve generalization.
- Random resize/crop and noise injection to emulate social-media transformations.

5. Interpretability & Explanation Generation
- Visual: Grad-CAM to produce heatmaps highlighting the regions that most influenced the classification. Implemented in `gradcam.py`.
- Textual: `gemini_explainer.py` produces short natural-language explanations mapping visual cues to likely artifacts (e.g., "texture mismatch near left eye boundary" or "unnatural color blending near object edge"). Combine heuristic templates with learned scoring from activation patterns.
- Present both forms in UI and log them with inference results.

6. Inference Pipeline
- Preprocessing: standardize input size, apply same normalization as training, pass through ensemble and aggregate probabilities.
- Postprocessing: generate Grad-CAM overlays and generate textual explanation from `gemini_explainer` outputs; return JSON payload for UI rendering. Inference code is in `utils/inference.py`.

---

## Status of Implementation

- Trained model weights present: `models/deit_tiny_trained.pth`, `models/efficientnet_b0_trained.pth`, and `models/haar_xception_trained.pth` (proof-of-concept checkpoints).
- Preprocessing utilities implemented in `utils/preprocessing.py`.
- Grad-CAM and explainer prototypes available in `utils/gradcam.py` and `utils/gemini_explainer.py`.
- Web UI scaffold exists: `app.py`, `templates/index.html`, and `static/` folders; integration of model inference and explainability into the UI remains to be finalized.
- Remaining work: finalize ensemble inference code, add robust compression tests, refine textual explanations, and complete end-to-end UI integration and performance testing.

---

## Conclusion

- The project has a clear plan across data, modeling, robustness, interpretability, and deployment phases.
- Early models and tooling are in place; next priorities are robust training for compression invariance, cross-domain evaluation, and final UI integration to demonstrate end-to-end functionality.

---

## Next Steps

- Finalize ensemble inference and integration into `app.py`.
- Run systematic robustness experiments across JPEG qualities and report metrics.
- Populate "Feedback from Guide / Reviewers" section after the next meeting and document actions taken.


---

*Generated for Capstone Review 1 — deliverable draft.*
