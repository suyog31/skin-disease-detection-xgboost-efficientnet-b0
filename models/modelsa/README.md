# DermaScope AI

Local multimodal skin-condition decision support. It combines the supplied EfficientNetB0 image probabilities (60%) and XGBoost symptom probabilities (40%) when both inputs are provided. With one input, it uses that model alone.

## Run it

Use Python **3.10–3.13** for TensorFlow (the machine's Python 3.14 cannot currently install TensorFlow), then run:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
 .\.venv\Scripts\python.exe backend\app.py

```

In a second terminal:

```powershell
node server.js
```

Open http://localhost:3000.

## API

`POST http://127.0.0.1:8000/predict` accepts JSON:

```json
{ "image": "data:image/jpeg;base64,...", "symptoms": { "itching": true, "age_years": 30, "gender": "Female", "affected_location": "Cheeks", "skin_type": "Combination" } }
```

Either `image` or `symptoms` may be omitted. The response includes class probabilities, symptom-level TreeSHAP contributions, and an expected-gradients SHAP approximation image overlay.

The service binds only to `127.0.0.1`, processes images in memory, and does not save uploads. It is educational decision support, not a medical diagnostic device.
