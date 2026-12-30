# ASL Sign Language to Text

Flask backend that recognises ASL letters from images, builds words and sentences,
suggests the next word and reads text aloud.


## Setup

```bash
cd backend
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```


## Model files

Place these in the project root, or set the environment variables:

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
