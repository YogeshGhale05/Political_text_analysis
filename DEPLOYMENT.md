# PolitiSense — Deployment Guide
## Political Sentiment Analysis Frontend + Backend

---

## What's in this package

```
political-sentiment-app/
├── app.py              ← Flask backend (serves the model via HTTP API)
├── index.html          ← Frontend UI (open in browser)
├── requirements.txt    ← Python dependencies
└── DEPLOYMENT.md       ← This guide
```

You also need these files from your training run (produced by the notebook):
```
word_tfidf_vectorizer.pkl
xgb_model.pkl
model_meta.json
```

---

## Step 1 — Verify your trained model files

After running the notebook, confirm these files exist in the **same folder**:

```bash
ls -lh word_tfidf_vectorizer.pkl xgb_model.pkl model_meta.json
```

If any are missing, re-run **Step 15 (Cell 36)** of the notebook.

---

## Step 2 — Set up your folder structure

Put everything in one folder:

```
my-app/
├── app.py                        ← from this package
├── index.html                    ← from this package
├── requirements.txt              ← from this package
├── word_tfidf_vectorizer.pkl     ← from your notebook output
├── xgb_model.pkl                 ← from your notebook output
└── model_meta.json               ← from your notebook output
```

---

## Step 3 — Create a Python virtual environment

```bash
# Navigate to your app folder
cd my-app

# Create virtual environment
python -m venv venv

# Activate it
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

---

## Step 4 — Install dependencies

```bash
pip install -r requirements.txt
```

This installs Flask, XGBoost, NLTK, VADER, and all other required libraries.

---

## Step 5 — Start the backend server

```bash
python app.py
```

You should see output like:

```
Loading model artifacts...
  Model loaded.  Positive threshold: 0.2847
 * Running on http://0.0.0.0:5000
```

Leave this terminal open — the server must be running for the frontend to work.

---

## Step 6 — Open the frontend

Simply open `index.html` in your web browser:

- **macOS:**   `open index.html`
- **Windows:** Double-click `index.html` or right-click → Open with Browser
- **Linux:**   `xdg-open index.html`

The status indicator at the top will turn **green** when the frontend successfully connects to your backend.

---

## Step 7 — Use the app

1. Type or paste any political text into the input box
2. Click **Analyse Sentiment** (or press Ctrl+Enter)
3. The model returns:
   - **Predicted sentiment:** Neutral / Positive / Negative
   - **Confidence scores** for all three classes (as percentages)
   - Whether the **calibrated Positive threshold** was applied
4. Use the sample pills to quickly test pre-loaded examples
5. Your analysis history is saved in browser localStorage

---

## API Endpoints (for developers)

### `POST /predict`
Accepts JSON body `{ "text": "..." }`, returns:
```json
{
  "label": "Negative",
  "class": 2,
  "confidence": {
    "Neutral": 0.1234,
    "Positive": 0.0821,
    "Negative": 0.7945
  },
  "threshold_applied": false,
  "threshold": 0.2847
}
```

### `GET /health`
Returns model status and configuration.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| Status dot stays red | Make sure `python app.py` is running in a separate terminal |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| `FileNotFoundError: xgb_model.pkl` | Copy the `.pkl` and `.json` files to the same folder as `app.py` |
| CORS error in browser | Make sure you're accessing `index.html` directly, not from a different server |
| Slow first prediction | Normal — NLTK and VADER initialise on first request |
| Port 5000 already in use | Change `port=5000` in `app.py` to another port (e.g. 5001), and update `API_BASE` in `index.html` accordingly |

---

## Running on a remote server (optional)

If you want to host the backend on a remote machine (e.g. AWS, GCP, DigitalOcean):

1. Copy all files to the server
2. Run `python app.py` on the server
3. In `index.html`, change:
   ```js
   const API_BASE = 'http://localhost:5000';
   ```
   to:
   ```js
   const API_BASE = 'http://YOUR_SERVER_IP:5000';
   ```
4. Make sure port 5000 is open in your firewall/security group

For production deployment, use `gunicorn` instead of the built-in Flask server:
```bash
pip install gunicorn
gunicorn -w 2 -b 0.0.0.0:5000 app:app
```
