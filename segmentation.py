from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision import transforms
from torchvision.ops import nms
import torch
import numpy as np
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
maskrcnn = maskrcnn_resnet50_fpn(pretrained=True).eval().to(device)
transform = transforms.Compose([
    transforms.ToTensor()
])

def segment_food_image(image: Image.Image):
    image = image.convert("RGB")
    image_resized = image.copy()
    image_resized.thumbnail((512, 512))
    img_tensor = transform(image_resized).unsqueeze(0).to(device)

    with torch.no_grad():
        output = maskrcnn(img_tensor)[0]
    keep_indices = [i for i, score in enumerate(output["scores"]) if score > 0.7]
    if not keep_indices:
        print("No high-confidence masks detected.")
        return []

    boxes = output["boxes"][keep_indices]
    masks = output["masks"][keep_indices]
    scores = output["scores"][keep_indices]

    keep = nms(boxes, scores, iou_threshold=0.3)
    boxes = boxes[keep]
    masks = masks[keep]

    image_np = np.array(image_resized)
    segments = []

    for i, mask in enumerate(masks[:3]):
        binary_mask = mask[0].cpu().numpy() > 0.5
        masked_image = (image_np * binary_mask[:, :, None]).astype(np.uint8)
        segment_img = Image.fromarray(masked_image).resize((224, 224))

        segments.append({
            "segment_id": i,
            "image": segment_img
        })

    print(f"Mask R-CNN produced {len(segments)} segments")
    return segments
