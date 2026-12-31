<div align="center">

# 🤟 ASL Sign Language to Text

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?logo=react&logoColor=61DAFB)
![Vite](https://img.shields.io/badge/Vite-646CFF?logo=vite&logoColor=white)

</div>

Translates American Sign Language hand signs from a webcam into text.

- **Backend:** Flask, PyTorch (MobileNetV2), DistilGPT-2 next-word suggestions, pyttsx3 speech
- **Frontend:** React, Vite, Tailwind CSS, react-webcam, in `frontend/`

The first suggestions can take a few seconds while DistilGPT-2 loads in the background.


## ✨ Features

| Feature | What it does |
| --- | --- |
| 📷 Live detection | Reads a webcam frame every second and shows the letter and confidence |
| ✍️ Sentence builder | Commit letters, add spaces, delete or clear |
| 💡 Suggestions | Offers next words using DistilGPT-2 |
| 🔊 Speech | Reads the sentence aloud |

## 🧭 How it works

```mermaid
flowchart LR
    A[Webcam] --> B[React app]
    B -->|/predict| C[MobileNetV2]
    B -->|/buffer| D[Sentence buffer]
    B -->|/suggest| E[DistilGPT-2]
    B -->|/speak| F[Text to speech]
```

## 📁 Project structure

```text
├── backend/            Flask API and tests
├── frontend/           React app
├── notebooks/          Earlier CNN experiment
├── train_asl_torch.py  Model training
└── test_image.py       Single image prediction
```

## Setup

```bash
cd backend
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```


## Frontend

Needs Node.js 22.13 or newer. With the backend running:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. Press Enter to commit a letter, Space to finish a word and Backspace to delete.
Set `VITE_API_URL` if the backend is not at `http://127.0.0.1:5000`.

## Model files

Both files are included in the project root. To use others, set the environment variables:

| File | Variable |
| --- | --- |
| `asl_mobilenetv2_best.pth` | `ASL_MODEL_PATH` |
| `class_indices.json` | `ASL_CLASS_INDEX_PATH` |

`HOST` and `PORT` default to `0.0.0.0` and `5000`.


## API

`POST /predict` with `{"image": "<base64 or data URL>"}` returns `predicted_letter`,
`confidence` (percent) and `top5`.


`GET /buffer` returns `current_word`, `sentence` and `history`.
`POST /buffer` takes `{"action": "append|space|backspace|clear", "letter": "A"}`.


`POST /suggest` with `{"text": "..."}` returns up to three next-word suggestions.

`POST /speak` with `{"text": "..."}` returns WAV audio.

`GET /health` reports the device, class count and model readiness.


## Tests

```bash
cd backend
pip install -r requirements-dev.txt
pytest
```


## Training and testing the model

Put the dataset in `Train/` (one folder per class), or set `ASL_TRAIN_DIR`.

```bash
pip install -r requirements-train.txt
python train_asl_torch.py        # trains the model the backend uses
python test_image.py photo.jpg   # predict a single image
```

`train_asl.py` is a TensorFlow alternative. `notebooks/` holds an earlier custom CNN experiment.
