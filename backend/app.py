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


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
