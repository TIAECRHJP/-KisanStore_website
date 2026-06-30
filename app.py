"""
KisanStore — Smart Crop Storage Recommendation System
Flask web application that loads a pre-trained DecisionTreeClassifier
(model.pkl) and recommends Cold Storage / Normal Store / Sell Immediately
based on manually entered crop & environment details.
"""

import os
import joblib
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load the trained model
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
model = joblib.load(MODEL_PATH)

# ---------------------------------------------------------------------------
# Category lists — must stay in this exact (alphabetical) order because the
# model was trained with label-encoded integers. Index in this list == the
# integer value the model expects for that category.
# ---------------------------------------------------------------------------
CROPS = [
    "Banana", "Brinjal", "Cabbage", "Carrot", "Cauliflower", "Chilli",
    "Cotton", "Garlic", "Ginger", "Grapes", "Groundnut", "Maize", "Mango",
    "Mustard", "Onion", "Orange", "Paddy", "Potato", "Soybean", "Sugarcane",
    "Tomato", "Wheat",
]

SEASONS = ["Kharif", "Rabi", "Zaid"]

STATES = [
    "Andhra Pradesh", "Bihar", "Gujarat", "Haryana", "Karnataka",
    "Madhya Pradesh", "Maharashtra", "Punjab", "Rajasthan", "Tamil Nadu",
    "Uttar Pradesh", "West Bengal",
]

# Ideal storage reference data (for the advisory panel — independent of the
# ML model, used purely to give the farmer extra context)
CROP_ADVISORY = {
    "Wheat":   {"temp": "10-15", "humidity": "60-65", "shelf_life": "12-18 months", "method": "Sack / Silo / Metal Bin"},
    "Tomato":  {"temp": "12-15", "humidity": "85-90",  "shelf_life": "1-2 weeks",    "method": "Cold Storage / Crate"},
    "Potato":  {"temp": "4-7",   "humidity": "85-90",  "shelf_life": "4-6 months",   "method": "Cold Storage / Pit Storage"},
    "Onion":   {"temp": "0-4",   "humidity": "65-70",  "shelf_life": "4-6 months",   "method": "Ventilated Storage / Mesh Bags"},
    "Rice":    {"temp": "10-15", "humidity": "55-60",  "shelf_life": "12 months",    "method": "Sack / Silo"},
    "Paddy":   {"temp": "10-15", "humidity": "55-60",  "shelf_life": "12 months",    "method": "Sack / Silo"},
    "Maize":   {"temp": "10-15", "humidity": "60-65",  "shelf_life": "8-12 months",  "method": "Sack / Silo / Metal Bin"},
    "Mango":   {"temp": "10-13", "humidity": "85-90",  "shelf_life": "2-3 weeks",    "method": "Cold Storage / Crate"},
    "Banana":  {"temp": "13-14", "humidity": "85-95",  "shelf_life": "2-4 weeks",    "method": "Cold Storage / Ventilated Crate"},
    "default": {"temp": "10-15", "humidity": "60-70",  "shelf_life": "Varies by crop", "method": "Cool, Dry, Ventilated Storage"},
}


def get_advisory(crop, temperature, humidity):
    """Build a rule-based advisory (ideal range + risk warnings + tips),
    independent from the ML prediction, similar to the bilingual advisory
    screen in the KisanStore product."""
    ref = CROP_ADVISORY.get(crop, CROP_ADVISORY["default"])
    t_lo, t_hi = [float(x) for x in ref["temp"].split("-")]
    h_lo, h_hi = [float(x) for x in ref["humidity"].split("-")]

    issues = []
    if temperature > t_hi:
        issues.append(f"Temperature ({temperature}°C) is too high! This can spoil the crop.")
    elif temperature < t_lo:
        issues.append(f"Temperature ({temperature}°C) is too low! This may cause cold damage.")

    if humidity > h_hi:
        issues.append(f"Humidity ({humidity}%) is too high! This increases the risk of fungus and rot.")
    elif humidity < h_lo:
        issues.append(f"Humidity ({humidity}%) is too low! This may cause the crop to dry out.")

    risk_level = "High Risk" if issues else "Low Risk"

    tips = [
        "Dry the produce thoroughly before storing to reduce moisture content.",
        "Use clean, dry sacks or containers free from pests.",
        "Keep stored produce off the ground to avoid dampness.",
        "Inspect and turn/rotate stock periodically to prevent spoilage.",
    ]

    return {
        "ideal_temp": f"{ref['temp']}°C",
        "ideal_humidity": f"{ref['humidity']}%",
        "shelf_life": ref["shelf_life"],
        "method": ref["method"],
        "risk_level": risk_level,
        "issues": issues,
        "tips": tips,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    advisory = None
    form_data = {
        "crop": CROPS[0],
        "temperature": 25,
        "humidity": 60,
        "days_to_market": 7,
        "quantity": 100,
        "season": SEASONS[0],
        "state": STATES[0],
    }

    if request.method == "POST":
        try:
            crop = request.form.get("crop", CROPS[0])
            temperature = float(request.form.get("temperature", 0))
            humidity = float(request.form.get("humidity", 0))
            days_to_market = int(request.form.get("days_to_market", 0))
            quantity = float(request.form.get("quantity", 0))
            season = request.form.get("season", SEASONS[0])
            state = request.form.get("state", STATES[0])

            form_data.update({
                "crop": crop,
                "temperature": temperature,
                "humidity": humidity,
                "days_to_market": days_to_market,
                "quantity": quantity,
                "season": season,
                "state": state,
            })

            # Encode categoricals using their index position (label encoding)
            crop_enc = CROPS.index(crop)
            season_enc = SEASONS.index(season)
            state_enc = STATES.index(state)

            features = np.array([[
                crop_enc, temperature, humidity, days_to_market,
                quantity, season_enc, state_enc,
            ]])

            prediction = model.predict(features)[0]
            probabilities = model.predict_proba(features)[0]
            confidence = round(max(probabilities) * 100, 1)

            result = {
                "label": prediction,
                "confidence": confidence,
                "crop": crop,
                "temperature": temperature,
                "humidity": humidity,
                "days_to_market": days_to_market,
                "quantity": quantity,
                "season": season,
                "state": state,
            }

            advisory = get_advisory(crop, temperature, humidity)

        except Exception as e:
            result = {"error": str(e)}

    return render_template(
        "index.html",
        crops=CROPS,
        seasons=SEASONS,
        states=STATES,
        form_data=form_data,
        result=result,
        advisory=advisory,
    )


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
