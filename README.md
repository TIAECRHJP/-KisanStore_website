# KisanStore — Smart Crop Storage Recommendation System

A Flask web app that recommends **Cold Storage**, **Normal Store**, or **Sell
Immediately** for a farmer's crop, using a pre-trained scikit-learn
`DecisionTreeClassifier` (`model.pkl`). No CSV upload needed — values are
entered manually through a form.

---

## 1. Project Structure

```
kisanstore_app/
├── app.py                 # Flask application (routes + prediction logic)
├── model.pkl               # Pre-trained DecisionTreeClassifier
├── requirements.txt        # Python dependencies
├── render.yaml              # Render deployment config
├── Procfile                # Process file (gunicorn) for Render/Heroku-style hosts
├── templates/
│   └── index.html          # Main page (form + result + advisory)
└── static/
    └── style.css           # KisanStore styling
```

---

## 2. Run Locally in VS Code

### Step 1 — Open the folder
Open `kisanstore_app/` as the root folder in VS Code.

### Step 2 — Create a virtual environment
```bash
python -m venv venv
```

Activate it:
- **Windows**: `venv\Scripts\activate`
- **Mac/Linux**: `source venv/bin/activate`

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Run the app
```bash
python app.py
```

The app will start at: **http://127.0.0.1:5000**

Open that link in your browser — you'll see the same Crop Storage Advisory
form, recommendation result, and bilingual-style advisory panel from your
screenshots.

---

## 3. How It Works

1. The farmer fills in **Crop Type, Temperature, Humidity, Days to Market,
   Quantity, Season, State** — all through dropdowns/inputs, no file upload.
2. `app.py` label-encodes the Crop/Season/State dropdowns into the integer
   codes the model expects (the dropdown order **is** the encoding — do not
   reorder the `CROPS`, `SEASONS`, `STATES` lists in `app.py` unless you
   retrain the model with a new encoding).
3. The encoded feature vector is passed to `model.predict()` and
   `model.predict_proba()` to get the recommended storage action + the
   model's confidence.
4. A separate **rule-based advisory** (independent of the ML model) shows
   ideal temperature/humidity range, shelf life, recommended storage method,
   any risk warnings, and general storage tips — mirroring the advisory
   screen in your original product.

---

## 4. Deploying to Render

### Option A — One-click via `render.yaml` (recommended)
1. Push this folder to a GitHub repository.
2. Go to [render.com](https://render.com) → **New** → **Blueprint**.
3. Connect your GitHub repo. Render will detect `render.yaml` automatically
   and configure the build/start commands for you.
4. Click **Apply** — Render builds and deploys the app.
5. Once live, Render gives you a URL like:
   `https://kisanstore.onrender.com`

### Option B — Manual Web Service setup
1. Push this folder to GitHub.
2. On Render: **New** → **Web Service** → connect your repo.
3. Set:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app`
   - **Environment**: Python 3
4. Click **Create Web Service**.

Render automatically redeploys on every push to your connected branch.

---

## 5. Important Notes

- **`model.pkl` must stay in the project root** (same folder as `app.py`),
  since `app.py` loads it via a relative path.
- The Crop/State category lists in `app.py` were reconstructed since the
  original `LabelEncoder` wasn't saved alongside the model. If you have
  access to the original training notebook/encoder, replace the `CROPS` and
  `STATES` lists in `app.py` with the **exact** lists (in the exact order)
  used during training, to guarantee prediction accuracy.
- For production, never run with `debug=True` (already handled — `gunicorn`
  is used in production via `Procfile`/`render.yaml`).
