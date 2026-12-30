"""
ASL Sign Language → Text  |  Flask Backend
Endpoints:
    POST /predict      – image → predicted letter + confidence
    POST /buffer       – manage word/sentence buffer (append, space, backspace, clear)
    GET  /buffer       – get current buffer state
    POST /suggest      – next-word prediction via DistilGPT-2
    POST /speak        – text-to-speech (returns wav audio)
"""

import io, os, json, base64, tempfile, threading
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

# ── App ───────────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "asl_mobilenetv2_best.pth")
IDX_PATH   = os.path.join(BASE_DIR, "class_indices.json")

# ── Device ────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Device: {device}")

# ── Load class map ────────────────────────────────────────────────────────────
with open(IDX_PATH) as f:
    class_to_idx = json.load(f)
idx_to_class = {v: k for k, v in class_to_idx.items()}
NUM_CLASSES = len(idx_to_class)
print(f"[INFO] Classes: {NUM_CLASSES}")

# ── Load ASL model ────────────────────────────────────────────────────────────
asl_model = models.mobilenet_v2(weights=None)
asl_model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(asl_model.last_channel, NUM_CLASSES),
)
asl_model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
asl_model = asl_model.to(device)
asl_model.eval()
print("[INFO] ASL model loaded ✓")

# ── Image transform ──────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
