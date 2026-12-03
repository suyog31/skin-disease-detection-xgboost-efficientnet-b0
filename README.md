# Skin Disease Detection Using XGBoost and EfficientNet-B0

DermaScope AI is a local, multimodal skin-condition decision-support application. It analyzes:

- A skin image using a trained EfficientNet-B0 model.
- Reported symptoms and patient profile information using trained XGBoost models.
- Both inputs together using reliability-weighted dynamic fusion.

The application also displays class probabilities and symptom-level SHAP explanations.

> **Medical disclaimer:** This project is for educational and research purposes only. It is not a medical diagnostic device and must not replace assessment by a qualified healthcare professional.

## Supported conditions

The bundled models classify the following conditions:

- Acne
- Actinic Keratosis
- Eczema
- Melasma
- Psoriasis
- Rosacea
- Vitiligo

## Project structure

```text
models/
└── modelsa/
    ├── backend/
    │   └── app.py                  # Local Python inference API
    ├── frontend/
    │   ├── index.html              # Web interface
    │   ├── app.js
    │   └── style.css
    ├── models/                     # Saved EfficientNet-B0 and XGBoost models
    ├── requirements.txt            # Python dependencies
    ├── package.json                # Frontend server configuration
    └── server.js                   # Static frontend server
```

## Requirements

- Python 3.10–3.13
- Node.js and npm
- A modern web browser

TensorFlow may not yet support Python 3.14 in all environments, so Python 3.13 is recommended.

## Installation

From the repository root, open PowerShell and run:

```powershell
cd models\modelsa

py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
npm install
```

If PowerShell blocks virtual-environment activation, run the Python commands through the environment directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Running the application

Start the Python inference API in the first terminal:

```powershell
cd models\modelsa
.\.venv\Scripts\python.exe backend\app.py
```

The API runs at `http://127.0.0.1:8000`.

In a second terminal, start the frontend server:

```powershell
cd models\modelsa
npm start
```

Open the application in your browser:

```text
http://localhost:3000
```

## How it works

1. The user uploads an image, enters symptoms, or provides both.
2. EfficientNet-B0 produces image-class probabilities when an image is supplied.
3. XGBoost processes symptom, demographic, and skin-profile features.
4. When both inputs are available, the API dynamically weights each model using prediction reliability and symptom completeness.
5. The application returns the predicted condition, probabilities, model mode, health information, and SHAP-based symptom explanations.

Images are processed in memory by the local API and are not saved by the application.

## API

### Health check

```http
GET http://127.0.0.1:8000/health
```

Example response:

```json
{"status":"ok"}
```

### Prediction

```http
POST http://127.0.0.1:8000/predict
Content-Type: application/json
```

The request may contain an image, symptoms, or both:

```json
{
  "image": "data:image/jpeg;base64,...",
  "symptoms": {
    "itching": true,
    "redness": true,
    "age_years": 30,
    "duration_weeks": 4,
    "sun_exposure_hours_per_week": 5,
    "gender": "Female",
    "affected_location": "Cheeks",
    "skin_type": "Combination"
  }
}
```

The response includes the predicted condition, confidence score, probabilities for all classes, health guidance, SHAP symptom contributions, and fusion information when both modalities are used.

## Model files

The saved model artifacts are located in `models/modelsa/models/`:

- `skin_disease_efficientnetb0_final.keras`
- `xgboost_symptoms_model.joblib`
- `xgboost_target_encoder.joblib`
- `xgboost_feature_columns.joblib`
- `xgboost_shap_explainer.joblib`
- `class_names.json`

## Limitations

- Predictions depend on the quality and representativeness of the training data.
- A model probability is not the same as clinical confidence.
- The application is intended for local demonstration and research.
- Seek professional medical advice for diagnosis, treatment, or urgent symptoms.

## License

No license has been specified yet. Add a license before redistributing this project.
