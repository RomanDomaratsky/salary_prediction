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
import joblib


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


def parse_pg_skill_list(value):
    """
    Універсальний парсер:
    - {a,b,c}
    - ["a", "b", "c"]
    - "a, b, c"
    - "a"
    - або вже list
    """
    if value is None:
        return []

    # Випадок, коли в DataFrame вже list
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]

    # Строковий формат
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []

        # 1) Postgres-формат: {a,b,c}
        if text.startswith("{") and text.endswith("}"):
            inner = text[1:-1]
            return [s.strip() for s in inner.split(",") if s.strip()]

        # 2) Python-список у строковому вигляді: ["a", "b"]
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = ast.literal_eval(text)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except Exception:
                pass

        # 3) Проста строка з комами: "a, b, c"
        if "," in text:
            return [s.strip() for s in text.split(",") if s.strip()]

        # 4) Просто один скіл: "Python"
        return [text]

    # Якщо щось інше (int/float і т.д.)
    return [str(value).strip()]


def clean_skills(skills):
    cleaned = []
    for s in skills:
        s_lower = str(s).lower().strip()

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
def one_hot_encode_skills(df: pd.DataFrame, top_skills):
    rows = []
    for skills in df["skills_list"]:
        sset = set(skills)
        row = [1 if skill in sset else 0 for skill in top_skills]
        rows.append(row)
    return np.array(rows, dtype=np.float32)


# ============================================================
# 5. TF-IDF TEXT FEATURES (ЗМЕНШЕНИЙ РОЗМІР)
# ============================================================
def build_text_features(df: pd.DataFrame):
    df["text"] = (
        df["title"].fillna("") + " " +
        df["description"].fillna("") + " " +
        df["skills_list"].apply(lambda x: " ".join(x))
    )

    vectorizer = TfidfVectorizer(
        max_features=3000,      # було 5000 — тепер легше
        ngram_range=(1, 2),
        min_df=5               # було 3 — менше рідкісних слів
    )

    X_text = vectorizer.fit_transform(df["text"])
    return X_text, vectorizer


# ============================================================
# 6. ENCODE CATEGORY & LOCATION
# ============================================================
def encode_category_location(train_df: pd.DataFrame,
                             pred_df: pd.DataFrame,
                             full_df: pd.DataFrame):
    cat_encoder = LabelEncoder()
    loc_encoder = LabelEncoder()

    # fit on full dataset, not only train
    cat_encoder.fit(full_df["category"].astype(str))
    loc_encoder.fit(full_df["location"].astype(str))

    train_df.loc[:, "category_enc"] = cat_encoder.transform(train_df["category"].astype(str))
    train_df.loc[:, "location_enc"] = loc_encoder.transform(train_df["location"].astype(str))

    pred_df.loc[:, "category_enc"] = cat_encoder.transform(pred_df["category"].astype(str))
    pred_df.loc[:, "location_enc"] = loc_encoder.transform(pred_df["location"].astype(str))

    X_train_catloc = csr_matrix(train_df[["category_enc", "location_enc"]].values.astype(np.float32))
    X_pred_catloc = csr_matrix(pred_df[["category_enc", "location_enc"]].values.astype(np.float32))

    return X_train_catloc, X_pred_catloc


# ============================================================
# 7. TRAIN MODEL (ТРОХИ ЛЕГШИЙ)
# ============================================================
def train_xgb(X, y):
    model = XGBRegressor(
        n_estimators=300,          # було 400
        max_depth=7,               # було 8
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        objective="reg:squarederror",
        n_jobs=4
    )
    model.fit(X, y)
    return model


# ============================================================
# 8. SAVE PREDICTIONS BACK TO DB (якщо треба)
# ============================================================
def update_database(pred_df: pd.DataFrame):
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
    train_df = df[df["salary_average"].notna()].copy()
    pred_df = df[df["salary_average"].isna()].copy()

    if train_df.empty:
        print("❌ No rows with salary_average — nothing to train on.")
        return

    print(f"   Train rows: {len(train_df)}, to predict: {len(pred_df)}")

    print("📊 Building top skills...")
    top_skills = build_top_skills(train_df, top_n=200)
    print(f"   Top skills: {len(top_skills)}")

    print("📦 Encoding skills...")
    X_train_sk = one_hot_encode_skills(train_df, top_skills)
    X_pred_sk = one_hot_encode_skills(pred_df, top_skills) if len(pred_df) > 0 else np.empty((0, len(top_skills)), dtype=np.float32)

    print("✍️ Building TF-IDF features...")
    X_text_train, tfidf = build_text_features(train_df)
    if len(pred_df) > 0:
        X_text_pred = tfidf.transform(
            pred_df["title"].fillna("") + " " +
            pred_df["description"].fillna("") + " " +
            pred_df["skills_list"].apply(lambda x: " ".join(x))
        )
    else:
        X_text_pred = csr_matrix((0, X_text_train.shape[1]), dtype=np.float32)

    print("🌍 Encoding category/location...")
    X_train_catloc, X_pred_catloc = encode_category_location(train_df, pred_df, df)

    print("🔗 Combining matrices...")
    X_train = hstack([X_text_train, csr_matrix(X_train_sk), X_train_catloc])
    X_pred = hstack([X_text_pred, csr_matrix(X_pred_sk), X_pred_catloc])

    # 🔽 Приводимо до float32, щоб зменшити навантаження на памʼять
    X_train = X_train.astype(np.float32)
    X_pred = X_pred.astype(np.float32)
    y_train = train_df["salary_average"].astype(np.float32)

    print("🚀 Training model...")
    model = train_xgb(X_train, y_train)

    print("💾 Saving model & artifacts to models/ ...")
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/salary_model_xgb.pkl")
    joblib.dump(tfidf, "models/job_text_vectorizer.pkl")
    joblib.dump(top_skills, "models/job_top_skills.pkl")

    if len(pred_df) > 0:
        print("🤖 Predicting for rows without salary...")
        pred_df["predicted_salary"] = model.predict(X_pred)
        print(pred_df[["job_id", "predicted_salary"]].head())

        # Якщо захочеш оновлювати БД — розкоментуй:
        # print("💾 Updating database...")
        # update_database(pred_df)
    else:
        print("ℹ No rows with missing salary_average — nothing to predict.")

    print("✅ DONE — Salary prediction pipeline completed!")


if __name__ == "__main__":
    main()
