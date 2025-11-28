import os
import psycopg2
import pandas as pd
import numpy as np
from collections import Counter
from dotenv import load_dotenv

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from scipy.sparse import hstack, csr_matrix

from xgboost import XGBRegressor
import re


# ============================================================
# 1. LOAD DATA FROM DATABASE
# ============================================================

def load_data():
    load_dotenv()

    conn = psycopg2.connect(
        host=os.getenv("DB_HOST"),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        port=os.getenv("DB_PORT")
    )

    df = pd.read_sql("""
        SELECT job_id, title, description, skills, salary_average, category, location
        FROM jobs
    """, conn)

    conn.close()
    return df


# ============================================================
# 2. SKILLS PARSING + SOFT SKILL CLEANING
# ============================================================
SOFT_SKILLS = {
    "комунікабельність", "стресостійкість", "відповідальність", "активність",
    "пунктуальність", "дисциплінованість", "стабільність", "організованість",
    "уважність", "бажання розвиватися", "креативність", "уміння працювати в команді",
    "робота в команді", "лідерські якості", "мотивація", "ініціативність",
    "самоорганізація", "наполегливість", "швидке навчання"
}


def parse_pg_skill_list(text):
    if not text or not isinstance(text, str):
        return []
    if not (text.startswith("{") and text.endswith("}")):
        return []

    text = text[1:-1]  # remove { }
    skills = [s.strip() for s in text.split(",") if s.strip()]
    return skills


def clean_skills(skills):
    cleaned = []
    for s in skills:
        s_lower = s.lower().strip()

        # remove soft skills
        if s_lower in SOFT_SKILLS:
            continue

        # remove garbage
        if len(s_lower) < 2:
            continue

        cleaned.append(s_lower)

    return cleaned


def process_skills_column(df):
    df["skills_list"] = df["skills"].apply(parse_pg_skill_list)
    df["skills_list"] = df["skills_list"].apply(clean_skills)
    return df


# ============================================================
# 3. BUILD TOP-N SKILLS VOCABULARY
# ============================================================
def build_top_skills(df, top_n=200):
    all_skills = []
    for skills in df["skills_list"]:
        all_skills.extend(skills)

    counter = Counter(all_skills)
    top = [skill for skill, _ in counter.most_common(top_n)]
    return top


# ============================================================
# 4. ONE-HOT ENCODE TOP SKILLS
# ============================================================
def one_hot_encode_skills(df, top_skills):
    rows = []
    for skills in df["skills_list"]:
        sset = set(skills)
        row = [1 if skill in sset else 0 for skill in top_skills]
        rows.append(row)
    return np.array(rows)


# ============================================================
# 5. TF-IDF TEXT FEATURES
# ============================================================
def build_text_features(df):
    df["text"] = (
            df["title"].fillna("") + " " +
            df["description"].fillna("") + " " +
            df["skills_list"].apply(lambda x: " ".join(x))
    )

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=3
    )

    X_text = vectorizer.fit_transform(df["text"])
    return X_text, vectorizer


# ============================================================
# 6. ENCODE CATEGORY & LOCATION
# ============================================================
def encode_category_location(train_df, pred_df):
    cat_encoder = LabelEncoder()
    loc_encoder = LabelEncoder()

    train_df["category_enc"] = cat_encoder.fit_transform(train_df["category"].astype(str))
    train_df["location_enc"] = loc_encoder.fit_transform(train_df["location"].astype(str))

    pred_df["category_enc"] = cat_encoder.transform(pred_df["category"].astype(str))
    pred_df["location_enc"] = loc_encoder.transform(pred_df["location"].astype(str))

    # convert to sparse matrices for hstack
    X_train_catloc = csr_matrix(train_df[["category_enc", "location_enc"]].values)
    X_pred_catloc = csr_matrix(pred_df[["category_enc", "location_enc"]].values)

    return X_train_catloc, X_pred_catloc


# ============================================================
# 7. TRAIN MODEL
# ============================================================
def train_xgb(X, y):
    model = XGBRegressor(
        n_estimators=400,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist"
    )
    model.fit(X, y)
    return model


# ============================================================
# 8. SAVE PREDICTIONS BACK TO DB
# ============================================================
def update_database(pred_df):
    load_dotenv()

    conn = psycopg2.connect(
        host=os.getenv("DB_HOST"),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        port=os.getenv("DB_PORT")
    )
    cur = conn.cursor()

    for _, row in pred_df.iterrows():
        cur.execute("""
            UPDATE jobs
            SET salary_average = %s
            WHERE job_id = %s
        """, (float(row["predicted_salary"]), row["job_id"]))

    conn.commit()
    conn.close()


# ============================================================
# 9. MAIN PIPELINE
# ============================================================
def main():
    print("📥 Loading data...")
    df = load_data()

    print("🧹 Processing skills...")
    df = process_skills_column(df)

    # Split train/predict sets
    train_df = df[df["salary_average"].notna()]
    pred_df = df[df["salary_average"].isna()]

    print("📊 Building top skills...")
    top_skills = build_top_skills(train_df, top_n=200)

    print("📦 Encoding skills...")
    X_train_sk = one_hot_encode_skills(train_df, top_skills)
    X_pred_sk = one_hot_encode_skills(pred_df, top_skills)

    print("✍️ Building TF-IDF features...")
    X_text_train, tfidf = build_text_features(train_df)
    X_text_pred = tfidf.transform(
        pred_df["title"].fillna("") + " " +
        pred_df["description"].fillna("") + " " +
        pred_df["skills_list"].apply(lambda x: " ".join(x))
    )

    print("🌍 Encoding category/location...")
    X_train_catloc, X_pred_catloc = encode_category_location(train_df, pred_df)

    print("🔗 Combining matrices...")
    X_train = hstack([X_text_train, csr_matrix(X_train_sk), X_train_catloc])
    X_pred = hstack([X_text_pred, csr_matrix(X_pred_sk), X_pred_catloc])

    y_train = train_df["salary_average"].astype(float)

    print("🚀 Training model...")
    model = train_xgb(X_train, y_train)

    print("🤖 Predicting...")
    pred_df["predicted_salary"] = model.predict(X_pred)
    print(pred_df)

    # print("💾 Updating database...")
    # update_database(pred_df)

    print("✅ DONE — Salary prediction pipeline completed!")


if __name__ == "__main__":
    main()
