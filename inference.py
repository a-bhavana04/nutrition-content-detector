from typing import List
from PIL import Image
import base64
import requests
import io
import time

def image_to_base64(img: Image.Image) -> str:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()

def identify_food_items(segments: List[dict]):
    identified = []
    print("Sending segments to LLaVA...")

    prompt = (
        "You are an international food recognition assistant. "
        "Carefully examine the food item shown in the image and reply with just the name of the food (e.g., 'grilled chicken', 'steamed rice', 'green peas'). "
        "Do not include any extra text or explanations—only the food name in lowercase."
    )

    for seg in segments:
        print(f"Sending segment {seg['segment_id']} to LLaVA")
        start = time.time()
        image_b64 = image_to_base64(seg["image"])

        payload = {
            "model": "llava",
            "prompt": prompt,
            "images": [image_b64],
            "stream": False
        }

        try:
            response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=20)
            response.raise_for_status()
            label = response.json().get("response", "unknown").strip().lower()
        except Exception as e:
            print(f"Error for segment {seg['segment_id']}: {e}")
            label = "unknown"

        print(f"Received label: {label} in {time.time() - start:.2f} seconds")
        identified.append({
            "segment_id": seg["segment_id"],
            "label": label
        })
    return identified