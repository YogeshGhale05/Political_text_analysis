"""
Political Sentiment Analysis — Flask Backend
Serves the XGBoost model trained in Sentiment_analyse_refined_copy.ipynb
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import json
import numpy as np
import re
import string
import warnings
warnings.filterwarnings('ignore')

# ── NLTK & text processing ──────────────────────────────────────────────────
import nltk
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from scipy.sparse import hstack, csr_matrix
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import ftfy
import contractions

# ── Flask app ───────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)   # Allow requests from frontend (different port / domain)

# ── Load saved artifacts ────────────────────────────────────────────────────
print("Loading model artifacts...")
word_tfidf = joblib.load("word_tfidf_vectorizer.pkl")
model      = joblib.load("xgb_model.pkl")

with open("model_meta.json") as f:
    meta = json.load(f)

BEST_THRESHOLD   = meta["positive_threshold"]
LABEL_MAP        = {int(k): v for k, v in meta["label_map"].items()}
MINORITY_IDX     = meta["minority_class_idx"]   # 1 (Positive)

print(f"  Model loaded.  Positive threshold: {BEST_THRESHOLD:.4f}")

# ── Text processing helpers (mirrored from notebook) ────────────────────────
stop_words = set(stopwords.words("english"))
ps         = PorterStemmer()
vader      = SentimentIntensityAnalyzer()


def fix_encoding(text):
    return ftfy.fix_text(text)

def remove_devanagari(text):
    return re.sub(r"[\u0900-\u097F]+", "", text)

def remove_garbled(text):
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def remove_urls(text):
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"www\.\S+", "", text)
    return re.sub(r"\s+", " ", text).strip()

def remove_hashtags(text):  return re.sub(r"#\w+", "", text)
def remove_mentions(text):  return re.sub(r"@\w+", "", text)

def remove_emojis(text):
    emoji_pattern = re.compile(
        "["
        u"\U0001F600-\U0001F64F"
        u"\U0001F300-\U0001F5FF"
        u"\U0001F680-\U0001F6FF"
        u"\U0001F1E0-\U0001F1FF"
        u"\U00002500-\U00002BEF"
        u"\U00002702-\U000027B0"
        u"\U000024C2-\U0001F251"
        "]+", flags=re.UNICODE
    )
    return emoji_pattern.sub("", text)

def clean_text(text):
    if text is None or str(text).strip() == "nan":
        return ""
    text = str(text)
    text = fix_encoding(text)
    text = remove_devanagari(text)
    text = remove_urls(text)
    text = remove_hashtags(text)
    text = remove_mentions(text)
    text = remove_emojis(text)
    text = remove_garbled(text)
    text = contractions.fix(text)
    return text.strip()

def pre_clean(text):
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"\t+", " ", text)
    text = re.sub(r"[%\-/]", " ", text)
    text = re.sub(r"\d+", "", text)
    text = text.lower()
    return re.sub(r"\s+", " ", text).strip()

def stem_pipeline(text):
    text   = pre_clean(text)
    tokens = text.split()
    return [
        ps.stem(token)
        for token in tokens
        if token not in stop_words
        and token not in string.punctuation
        and len(token) > 2
    ]

def get_vader_features(text):
    scores = vader.polarity_scores(str(text))
    return [scores["pos"], scores["neg"], scores["neu"], scores["compound"]]


# ── Core inference ───────────────────────────────────────────────────────────
def predict_sentiment(text, threshold=None):
    if threshold is None:
        threshold = BEST_THRESHOLD

    cleaned   = clean_text(text)
    tokens    = stem_pipeline(cleaned)
    token_str = " ".join(tokens)

    word_vec  = word_tfidf.transform([token_str])
    vader_vec = csr_matrix([get_vader_features(cleaned)])
    X         = hstack([word_vec, vader_vec])

    proba = model.predict_proba(X)[0]       # shape (3,)
    pred  = int(np.argmax(proba))

    # Calibrated threshold override for Positive class
    if proba[MINORITY_IDX] >= threshold:
        pred = MINORITY_IDX

    return {
        "label":     LABEL_MAP[pred],
        "class":     pred,
        "confidence": {
            "Neutral":  round(float(proba[0]), 4),
            "Positive": round(float(proba[1]), 4),
            "Negative": round(float(proba[2]), 4),
        },
        "threshold_applied": bool(proba[MINORITY_IDX] >= threshold),
        "threshold":         round(threshold, 4),
    }


# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided."}), 400

    try:
        result = predict_sentiment(text)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": "XGBoost Political Sentiment Classifier",
        "classes": list(LABEL_MAP.values()),
        "positive_threshold": BEST_THRESHOLD,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
