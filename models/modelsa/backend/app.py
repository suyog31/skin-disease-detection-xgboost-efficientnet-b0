"""Local inference API for the skin-condition assistant.

Run: python backend/app.py
The API deliberately stays local; uploaded images are processed in memory only.
"""
from __future__ import annotations

import base64
import io
import json
import os
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
FEATURES = [
    "itching", "redness", "pain_tenderness", "burning_sensation", "scaling_flaking",
    "dry_skin", "oily_skin", "bumps_pustules", "blackheads_whiteheads", "rough_scaly_patch",
    "well_defined_patch", "pigment_darkening", "pigment_loss_lightening", "visible_blood_vessels",
    "flushing_blushing", "swelling", "crusting_oozing", "worsens_with_sun", "worsens_with_stress",
    "hormonal_correlation", "family_history", "symmetrical_distribution", "known_allergies",
    "age_years", "duration_weeks", "sun_exposure_hours_per_week", "gender", "affected_location", "skin_type",
]
DISPLAY = {name: name.replace("_", " ").title() for name in FEATURES}
HEALTH_TIPS = {
    "Acne": {"title": "Gentle acne care", "text": "Use a gentle, non-abrasive cleanser, avoid picking or scrubbing, and choose non-comedogenic sunscreen and skin products."},
    "Actinic Keratosis": {"title": "Protect and get it checked", "text": "Use broad-spectrum sun protection and arrange an in-person dermatology assessment. New, persistent, bleeding, or changing rough patches need clinical evaluation."},
    "Eczema": {"title": "Support the skin barrier", "text": "Use a fragrance-free moisturizer regularly, especially after bathing, and avoid products that sting or irritate your skin. Seek care for spreading redness, warmth, pus, fever, or significant pain."},
    "Melasma": {"title": "Prioritize sun protection", "text": "Daily broad-spectrum sunscreen, shade, and protective clothing can help prevent darkening. A clinician can confirm the cause of pigmentation before treatment."},
    "Psoriasis": {"title": "Moisturize and notice triggers", "text": "Use a fragrance-free moisturizer and note possible triggers such as skin irritation or stress. Arrange medical review if you have joint pain, extensive skin involvement, or a major flare."},
    "Rosacea": {"title": "Keep care gentle", "text": "Use gentle, fragrance-free products, daily sun protection, and consider tracking flushing triggers such as heat, sun, alcohol, or spicy foods."},
    "Vitiligo": {"title": "Protect lighter areas", "text": "Use broad-spectrum sunscreen and protective clothing on lighter patches, which can burn more easily. A dermatologist can confirm the cause of pigment loss and discuss options."},
}


class Predictor:
    def __init__(self):
        # The current symptom model is a complete scikit-learn Pipeline.  Its
        # ColumnTransformer contains the fitted categorical OneHotEncoder, so
        # it must receive the original categorical strings (not the integer
        # encodings used by the previous model bundle).
        self.symptom_model = joblib.load(MODELS / "xgboost_symptoms_model.joblib")
        self.target_encoder = joblib.load(MODELS / "xgboost_target_encoder.joblib")
        self.feature_columns = joblib.load(MODELS / "xgboost_feature_columns.joblib")
        self.symptom_explainer = joblib.load(MODELS / "xgboost_shap_explainer.joblib")
        self.symptom_class_names = list(self.target_encoder.classes_)
        expected_features = list(getattr(self.symptom_model, "feature_names_in_", self.feature_columns))
        if self.feature_columns != expected_features:
            raise RuntimeError("The XGBoost feature-column file does not match the saved symptom model.")
        self.symptom_feature_names = list(
            self.symptom_model.named_steps["preprocess"].get_feature_names_out()
        )
        self.class_names = json.loads((MODELS / "class_names.json").read_text())
        # Correct a known spelling mismatch in the image model's class metadata.
        self.class_names = ["Psoriasis" if x == "Psoraisis" else x for x in self.class_names]
        if self.class_names != self.symptom_class_names:
            raise RuntimeError(
                "Image and XGBoost class orders differ; they cannot be safely combined."
            )
        # Do not make symptom/XGBoost predictions depend on TensorFlow.  Image
        # dependencies and weights are loaded only if an image is submitted.
        self.tf = None
        self.image_model = None

    def symptom_vector(self, data: dict) -> pd.DataFrame:
        values = []
        for feature in self.feature_columns:
            value = data.get(feature, 0)
            if feature in {"gender", "affected_location", "skin_type"}:
                value = str(value).strip()
                if not value:
                    raise ValueError(f"{DISPLAY[feature]} is required")
            elif feature in {"age_years", "duration_weeks", "sun_exposure_hours_per_week"}:
                value = float(value)
                if value < 0:
                    raise ValueError(f"{DISPLAY[feature]} cannot be negative")
                if feature == "age_years" and value > 100:
                    raise ValueError("Age Years cannot be greater than 100")
            else:
                value = 1 if value in (True, 1, "1", "true", "True") else 0
            values.append(value)
        # Preserve feature names: models that use a scikit-learn
        # ColumnTransformer select columns by name and reject NumPy arrays.
        return pd.DataFrame([values], columns=self.feature_columns)

    def symptoms(self, data: dict):
        vector = self.symptom_vector(data)
        probabilities = self.symptom_model.predict_proba(vector)[0]
        # TreeExplainer was saved for the XGBoost estimator, whose inputs are
        # the 38 columns produced by the pipeline's fitted preprocessor.
        transformed = self.symptom_model.named_steps["preprocess"].transform(vector)
        # SHAP is class-specific. Explain the class selected by the symptoms model.
        selected = int(np.argmax(probabilities))
        raw = self.symptom_explainer.shap_values(transformed)
        if isinstance(raw, list):
            contributions = raw[selected][0]
        else:
            raw = np.asarray(raw)
            contributions = raw[0, :, selected] if raw.ndim == 3 else raw[0]
        top = sorted(
            ({"feature": self._display_transformed_feature(f), "value": self._display_transformed_value(f, transformed[0, i]), "shap": round(float(contributions[i]), 4)}
             for i, f in enumerate(self.symptom_feature_names)), key=lambda item: abs(item["shap"]), reverse=True)[:8]
        return probabilities, top

    @staticmethod
    def _display_transformed_feature(feature):
        return feature.replace("_", " ").title()

    @staticmethod
    def _display_transformed_value(feature, value):
        if feature in {"age_years", "duration_weeks", "sun_exposure_hours_per_week"}:
            return round(float(value), 1)
        return "Yes" if value else "No"

    def image(self, data_url: str):
        if self.image_model is None:
            try:
                import tensorflow as tf
                self.tf = tf
                self.image_model = tf.keras.models.load_model(MODELS / "skin_disease_efficientnetb0_final.keras")
            except ImportError as error:
                raise RuntimeError("Image analysis requires TensorFlow. Install dependencies with: pip install -r requirements.txt") from error
        encoded = data_url.split(",", 1)[-1]
        raw = base64.b64decode(encoded)
        source = Image.open(io.BytesIO(raw)).convert("RGB")
        # Model input shape is read from the saved model rather than assumed.
        height, width = self.image_model.input_shape[1:3]
        resized = source.resize((width, height))
        # EfficientNet in this saved model already contains a Rescaling(1/255)
        # layer. Passing normalized pixels here would apply that conversion twice
        # and make most images look almost black to the classifier.
        array = np.asarray(resized, dtype=np.float32)
        probabilities = self.image_model.predict(array[None, ...], verbose=0)[0]
        return probabilities

    @staticmethod
    def _prediction_reliability(probabilities: np.ndarray) -> float:
        """Return a 0--1 reliability score from a model probability vector.

        A model receives more fusion weight only when its distribution is both
        decisive (low normalized entropy) and separated from its runner-up.
        The score is not a clinical confidence measure; it measures agreement
        within this model's own output.
        """
        probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1.0)
        probabilities /= probabilities.sum()
        classes = len(probabilities)
        entropy = -np.sum(probabilities * np.log(probabilities)) / np.log(classes)
        ordered = np.sort(probabilities)[::-1]
        margin = ordered[0] - ordered[1] if classes > 1 else ordered[0]
        return float(np.clip(0.70 * (1.0 - entropy) + 0.30 * margin, 0.0, 1.0))

    def _symptom_reliability(self, probabilities: np.ndarray, symptoms: dict) -> float:
        """Combine model decisiveness with how much symptom evidence was supplied."""
        selected = sum(bool(symptoms.get(feature)) for feature in FEATURES[:23])
        # Selected symptoms are the useful evidence signal. Demographic/profile
        # fields are required by the trained model and therefore not counted as
        # reported clinical symptoms.
        completeness = min(selected / 6.0, 1.0)
        return 0.75 * self._prediction_reliability(probabilities) + 0.25 * completeness

    def _dynamic_fusion(self, image_probs: np.ndarray, symptom_probs: np.ndarray, symptoms: dict):
        """Fuse modalities using per-assessment reliability instead of fixed weights."""
        image_reliability = self._prediction_reliability(image_probs)
        symptom_reliability = self._symptom_reliability(symptom_probs, symptoms)
        # A small floor ensures that an available modality remains represented,
        # including when its prediction distribution is nearly uniform.
        image_score = 0.10 + image_reliability
        symptom_score = 0.10 + symptom_reliability
        total = image_score + symptom_score
        image_weight = image_score / total
        symptom_weight = symptom_score / total
        return (
            image_weight * image_probs + symptom_weight * symptom_probs,
            {"image": round(image_weight, 3), "symptoms": round(symptom_weight, 3),
             "image_reliability": round(image_reliability, 3),
             "symptom_reliability": round(symptom_reliability, 3)},
        )

    def predict(self, payload: dict):
        has_image = bool(payload.get("image"))
        has_symptoms = bool(payload.get("symptoms"))
        if not has_image and not has_symptoms:
            raise ValueError("Provide an image, symptoms, or both.")
        image_probs = symptom_probs = None
        symptom_shap = None
        if has_image:
            image_probs = self.image(payload["image"])
        if has_symptoms:
            symptom_probs, symptom_shap = self.symptoms(payload["symptoms"])
        fusion = None
        if image_probs is not None and symptom_probs is not None:
            combined, fusion = self._dynamic_fusion(image_probs, symptom_probs, payload["symptoms"])
            mode = "Dynamic fusion: image + symptoms"
        else:
            combined = image_probs if image_probs is not None else symptom_probs
            mode = "Image" if image_probs is not None else "Symptoms"
        combined = combined / combined.sum()
        order = np.argsort(combined)[::-1]
        prediction = self.class_names[int(order[0])]
        return {"mode": mode, "prediction": prediction, "confidence": round(float(combined[order[0]]) * 100, 1),
                "probabilities": [{"label": self.class_names[int(i)], "value": round(float(combined[i]) * 100, 2)} for i in order],
                "symptom_shap": symptom_shap,
                "fusion": fusion,
                "health_tip": HEALTH_TIPS[prediction],
                "note": "This is an educational decision-support result, not a medical diagnosis. Consult a qualified clinician."}


PREDICTOR = None
def predictor():
    global PREDICTOR
    if PREDICTOR is None: PREDICTOR = Predictor()
    return PREDICTOR

class API(BaseHTTPRequestHandler):
    def _json(self, status, data):
        encoded = json.dumps(data).encode(); self.send_response(status)
        self.send_header("Content-Type", "application/json"); self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(encoded))); self.end_headers(); self.wfile.write(encoded)
    def do_OPTIONS(self): self.send_response(204); self.send_header("Access-Control-Allow-Origin", "*"); self.send_header("Access-Control-Allow-Headers", "Content-Type"); self.end_headers()
    def do_GET(self):
        if self.path == "/health": self._json(200, {"status": "ok"})
        else: self._json(404, {"error": "Not found"})
    def do_POST(self):
        if self.path != "/predict": return self._json(404, {"error": "Not found"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > 12_000_000: raise ValueError("Image is too large (maximum 9 MB).")
            result = predictor().predict(json.loads(self.rfile.read(length)))
            self._json(200, result)
        except Exception as error:
            traceback.print_exc(); self._json(400, {"error": str(error)})

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000")); print(f"Inference API listening at http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), API).serve_forever()
