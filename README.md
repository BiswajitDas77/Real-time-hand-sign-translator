# ASL Sign Language to Text

Translates American Sign Language hand signs from a webcam into text.

- **Backend:** Flask, PyTorch (MobileNetV2), DistilGPT-2 next-word suggestions, pyttsx3 speech
- **Frontend:** React, Vite, Tailwind CSS, react-webcam (not yet in this repository)

The first suggestions can take a few seconds while DistilGPT-2 loads in the background.


## Setup

```bash
cd backend
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```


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
