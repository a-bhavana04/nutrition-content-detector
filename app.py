import gradio as gr
from PIL import Image
from segmentation import segment_food_image
from inference import identify_food_items
from retrieval import get_nutritional_info
from schema import NutritionResponse
import time

def process(image):
    print("Starting pipeline...")

    start = time.time()
    segments = segment_food_image(image)
    print(f"Segmentation complete — {len(segments)} segments in {time.time() - start:.2f} seconds")

    start = time.time()
    items = identify_food_items(segments)
    print(f"LLaVA identified {len(items)} items in {time.time() - start:.2f} seconds")

    start = time.time()
    nutrition = get_nutritional_info(items)
    print(f"RAG returned nutrition for {len(nutrition)} items in {time.time() - start:.2f} seconds")

    print("Pipeline complete.")
    response = NutritionResponse(food_items=nutrition)
    return image, [s['image'] for s in segments], [f"{i['label']}" for i in items], response.model_dump_json(indent=2)

demo = gr.Interface(
    fn=process,
    inputs=gr.Image(type="pil", label="Upload Food Image"),
    outputs=[
        gr.Image(type="pil", label="Original Image"),
        gr.Gallery(label="Segmented Crops"),
        gr.JSON(label="Predicted Labels (LLaVA)"),
        gr.Code(label="Nutrition JSON", language="json")
    ],
    title="Food Nutrition Estimator",
    description="This pipeline segments food images, identifies ingredients, and retrieves nutritional values."
)

if __name__ == "__main__":
    demo.launch()