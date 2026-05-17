import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

# ── Load dataset ──────────────────────────────
# Download from: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
df = pd.read_csv("fake_job_postings.csv")

# ── Build text feature ────────────────────────
df["text"] = (
    df["title"].fillna("") + " " +
    df["company_profile"].fillna("") + " " +
    df["description"].fillna("") + " " +
    df["requirements"].fillna("") + " " +
    df["benefits"].fillna("")
)

X = df["text"]
y = df["fraudulent"]

# ── Split ─────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Vectorize ─────────────────────────────────
tfidf = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2))
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec  = tfidf.transform(X_test)

# ── Train ─────────────────────────────────────
model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
model.fit(X_train_vec, y_train)

# ── Evaluate ──────────────────────────────────
print(classification_report(y_test, model.predict(X_test_vec)))

# ── Save BOTH together ────────────────────────
joblib.dump(tfidf,  "tfidf_vectorizer.pkl")
joblib.dump(model,  "fake_job_model.pkl")
print("✅ Saved tfidf_vectorizer.pkl and fake_job_model.pkl")