import os
import io
import base64
from groq import Groq, BadRequestError
from PIL import Image

def explain_prediction(face_pil, gradcam_pil, predicted_class, binary_result):
    """
    Forensic reasoning using Groq's Llama 4 Scout Vision model.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "Groq API Key missing. Forensic analysis skipped."

    client = Groq(api_key=api_key)

    # Helper: Convert PIL to Base64
    def pil_to_base64(pil_img):
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG")
        return base64.b64encode(buf.getvalue()).decode('utf-8')

    try:
        face_b64 = pil_to_base64(face_pil)
        grad_b64 = pil_to_base64(gradcam_pil)

        prompt = f"""
        Act as a Digital Forensics Expert.

        CONTEXT:
        - Image 1: A cropped face from a suspicious video.
        - Image 2: A Grad-CAM heatmap (RED areas = high model attention).

        RESULT: {binary_result} (Class: {predicted_class})

        TASK:
        Explain why the model predicted this result based on the visual evidence.
        Correlate the red heatmap regions with specific facial features (eyes, mouth, borders).
        Keep it to 3 concise sentences.
        """

        # VALID MODEL ID FOR 2026:
        # Replaced decommissioned 'llama-3.2' with 'llama-4-scout'
        model_id = "meta-llama/llama-4-scout-17b-16e-instruct"

        completion = client.chat.completions.create(
            model=model_id,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{face_b64}"}
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{grad_b64}"}
                        },
                    ],
                }
            ],
            temperature=0.1,
            max_tokens=300
        )

        return completion.choices[0].message.content.strip()

    except BadRequestError as e:
        print(f"Groq Request Error: {e}")
        return f"Analysis failed: {str(e)[:50]}..."

    except Exception as e:
        print(f"General Error: {e}")
        return "Expert analysis unavailable. Please rely on the heatmap visuals."