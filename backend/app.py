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
IMAGE_SIZE = (224, 224)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# ── GPT-2 for next-word suggestion ───────────────────────────────────────────
GPT2_NAME = "distilgpt2"
SUGGEST_CANDIDATES = 20
MAX_SUGGESTIONS = 3

gpt2_model = None
gpt2_tokenizer = None

def load_gpt2():
    global gpt2_model, gpt2_tokenizer
    try:
        from transformers import GPT2LMHeadModel, GPT2Tokenizer
        print("[INFO] Loading DistilGPT-2 …")
        gpt2_tokenizer = GPT2Tokenizer.from_pretrained(GPT2_NAME)
        gpt2_model = GPT2LMHeadModel.from_pretrained(GPT2_NAME)
        gpt2_model.eval()
        print("[INFO] DistilGPT-2 loaded ✓")
    except Exception as e:
        print(f"[WARN] Could not load GPT-2: {e}")

# Load GPT-2 in background so server starts fast
threading.Thread(target=load_gpt2, daemon=True).start()

# ── TTS engine ────────────────────────────────────────────────────────────────
TTS_RATE = 150

tts_engine = None
tts_lock = threading.Lock()

def init_tts():
    global tts_engine
    try:
        import pyttsx3
        tts_engine = pyttsx3.init()
        tts_engine.setProperty("rate", TTS_RATE)
        print("[INFO] TTS engine loaded ✓")
    except Exception as e:
        print(f"[WARN] TTS unavailable: {e}")

threading.Thread(target=init_tts, daemon=True).start()

# ── Buffer state ──────────────────────────────────────────────────────────────
buffer = {
    "current_word": "",
    "sentence": "",
    "history": [],          # list of completed words
}

def get_json_body():
    """Return the request body as a dict, or an empty dict if it is not one."""
    data = request.get_json(force=True, silent=True)
    return data if isinstance(data, dict) else {}


# ── Routes ────────────────────────────────────────────────────────────────────

def decode_image(img_b64):
    """Decode a base64 string or data URL into an RGB image."""
    if "," in img_b64:
        img_b64 = img_b64.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(img_b64))).convert("RGB")


@app.route("/predict", methods=["POST"])
def predict():
    """Accept a base64-encoded image, return predicted letter + confidence."""
    data = get_json_body()
    img_b64 = data.get("image", "")

    if not isinstance(img_b64, str) or not img_b64:
        return jsonify({"error": "No image"}), 400

    try:
        img = decode_image(img_b64)
    except Exception as e:
        return jsonify({"error": f"Bad image: {e}"}), 400

    tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = asl_model(tensor)
        probs = torch.softmax(out, dim=1)[0]

    top5_vals, top5_idx = probs.topk(min(5, NUM_CLASSES))
    predictions = []
    for i in range(len(top5_idx)):
        predictions.append({
            "letter": idx_to_class[top5_idx[i].item()],
            "confidence": round(top5_vals[i].item() * 100, 2),
        })

    return jsonify({
        "predicted_letter": predictions[0]["letter"],
        "confidence": predictions[0]["confidence"],
        "top5": predictions,
    })


@app.route("/buffer", methods=["GET"])
def get_buffer():
    """Return current buffer state."""
    return jsonify(buffer)


@app.route("/buffer", methods=["POST"])
def update_buffer():
    """
    Actions: append, space, backspace, clear
    Body:  { "action": "append", "letter": "A" }
    """
    data = get_json_body()
    action = data.get("action", "")

    if action == "append":
        letter = data.get("letter", "")
        if isinstance(letter, str) and letter and letter not in ("Nothing", "Space"):
            buffer["current_word"] += letter

    elif action == "space":
        if buffer["current_word"]:
            buffer["history"].append(buffer["current_word"])
            buffer["sentence"] += (" " if buffer["sentence"] else "") + buffer["current_word"]
            buffer["current_word"] = ""

    elif action == "backspace":
        if buffer["current_word"]:
            buffer["current_word"] = buffer["current_word"][:-1]
        elif buffer["history"]:
            last = buffer["history"].pop()
            # Remove last word from sentence
            words = buffer["sentence"].rsplit(" ", 1)
            buffer["sentence"] = words[0] if len(words) > 1 else ""
            buffer["current_word"] = last[:-1]   # restore minus one char

    elif action == "clear":
        buffer["current_word"] = ""
        buffer["sentence"] = ""
        buffer["history"] = []

    return jsonify(buffer)


@app.route("/suggest", methods=["POST"])
def suggest():
    """Next-word prediction using DistilGPT-2."""
    if gpt2_model is None or gpt2_tokenizer is None:
        return jsonify({"suggestions": [], "status": "model_loading"})

    data = get_json_body()
    text = data.get("text", buffer["sentence"])
    if not isinstance(text, str) or not text.strip():
        return jsonify({"suggestions": []})

    try:
        inputs = gpt2_tokenizer.encode(text, return_tensors="pt")
        with torch.no_grad():
            outputs = gpt2_model(inputs)
            logits = outputs.logits[:, -1, :]
            top_k = torch.topk(logits, SUGGEST_CANDIDATES).indices[0]

        suggestions = []
        seen = set()
        for idx in top_k:
            word = gpt2_tokenizer.decode(idx).strip()
            w_lower = word.lower()
            if w_lower and w_lower.isalpha() and w_lower not in seen and len(w_lower) > 1:
                seen.add(w_lower)
                suggestions.append(word)
            if len(suggestions) >= MAX_SUGGESTIONS:
                break

        return jsonify({"suggestions": suggestions})
    except Exception as e:
        return jsonify({"suggestions": [], "error": str(e)})


@app.route("/speak", methods=["POST"])
def speak():
    """TTS — returns a WAV file."""
    data = get_json_body()
    text = data.get("text", "")
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "No text"}), 400

    # Try pyttsx3 to save to file
    if tts_engine is not None:
        try:
            with tts_lock:
                tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                tmp.close()
                tts_engine.save_to_file(text, tmp.name)
                tts_engine.runAndWait()
            with open(tmp.name, "rb") as f:
                audio = io.BytesIO(f.read())
            os.remove(tmp.name)
            return send_file(audio, mimetype="audio/wav",
                             as_attachment=False, download_name="speech.wav")
        except Exception as e:
            return jsonify({"error": f"TTS failed: {e}", "fallback": "browser"}), 500

    return jsonify({"error": "TTS not available", "fallback": "browser"}), 200


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "device": str(device),
        "classes": NUM_CLASSES,
        "gpt2_ready": gpt2_model is not None,
        "tts_ready": tts_engine is not None,
    })


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
