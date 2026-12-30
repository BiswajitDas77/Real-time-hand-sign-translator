"""
ASL Hand Sign - Test on a single image
Usage:
    python test_image.py                     # prompts for image path
    python test_image.py path/to/image.jpg   # direct path
"""

import os, sys, json
import torch
from torchvision import models, transforms
from PIL import Image

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "asl_mobilenetv2_best.pth")
IDX_PATH   = os.path.join(BASE_DIR, "class_indices.json")
IMG_SIZE   = 224

# ── Load class names ──────────────────────────────────────────────────────────
with open(IDX_PATH) as f:
    class_to_idx = json.load(f)
idx_to_class = {v: k for k, v in class_to_idx.items()}
NUM_CLASSES = len(idx_to_class)

# ── Load model ────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.mobilenet_v2(weights=None)
model.classifier = torch.nn.Sequential(
    torch.nn.Dropout(0.3),
    torch.nn.Linear(model.last_channel, NUM_CLASSES),
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model = model.to(device)
model.eval()
print(f"Model loaded on {device} ({NUM_CLASSES} classes)\n")

# ── Transform (same as validation) ───────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ── Predict function ─────────────────────────────────────────────────────────
def predict(image_path):
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)
        top5 = torch.topk(probs, 5)

    print(f"Image: {image_path}")
    print("-" * 40)
    for i in range(5):
        idx = top5.indices[0][i].item()
        conf = top5.values[0][i].item() * 100
        label = idx_to_class[idx]
        bar = "█" * int(conf / 5)
        print(f"  {label:>8s}  {conf:5.1f}%  {bar}")
    print()
    top_label = idx_to_class[top5.indices[0][0].item()]
    top_conf = top5.values[0][0].item() * 100
    print(f"  ✅ Prediction: {top_label}  ({top_conf:.1f}% confidence)")
    print()

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = input("Enter image path: ").strip().strip('"')

    predict(path)
