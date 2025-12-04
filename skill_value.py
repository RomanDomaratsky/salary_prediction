import os
import ast
import psycopg2
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from xgboost import XGBRegressor
import shap
from dotenv import load_dotenv


# ============================================================
# 1. UNIVERSAL SKILL PARSER
# ============================================================
def parse_skill_list(value):
    if not value:
        return []

    if isinstance(value, list):
        return [str(x).strip() for x in value]

    if isinstance(value, str) and value.startswith("[") and value.endswith("]"):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed]
        except:
            pass

    if isinstance(value, str) and value.startswith("{") and value.endswith("}"):
        inner = value[1:-1]
        return [s.strip() for s in inner.split(",")]

    if isinstance(value, str) and "," in value:
        return [s.strip() for s in value.split(",")]

    return [str(value).strip()]


# ============================================================
# 2. SOFT SKILL REMOVAL
# ============================================================
SOFT_SKILLS = {
    "комунунікабельність", "стресостійкість", "відповідальність", "активність",
    "пунктуальність", "дисциплінованість", "стабільність", "організованість",
    "уважність", "бажання розвиватися", "креативність", "уміння працювати в команді",
    "робота в команді", "лідерські якості", "мотивація", "ініціативність",
    "самоорганізація", "наполегливість", "швидке навчання", "командна робота",
    "працьовитість"
}

def clean_skills(skills):
    cleaned = []
    for s in skills:
        s = str(s).strip().lower()
        if not s or len(s) < 2:
            continue
        if s in SOFT_SKILLS:
            continue
        cleaned.append(s)
    return cleaned


# ============================================================
# 3. LOAD DATA AND TOP SKILLS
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
        SELECT job_id, skills, salary_average
        FROM jobs
        WHERE salary_average IS NOT NULL
    """, conn)

    top = pd.read_sql("""
        SELECT skill_name
        FROM skill_stats
        ORDER BY count DESC
        LIMIT 300;
    """, conn)

    conn.close()
    return df, list(top["skill_name"])


# ============================================================
# 4. BUILD SKILL MATRIX
# ============================================================
def build_skill_matrix(df, top_skills):
    rows = []

    for raw in df["skills"]:
        parsed = parse_skill_list(raw)
        cleaned = clean_skills(parsed)
        sset = set(cleaned)

        row = [1 if sk in sset else 0 for sk in top_skills]
        rows.append(row)

    return csr_matrix(np.array(rows))


# ============================================================
# 5. TRAIN MODEL ONLY ON SKILLS
# ============================================================
def train_model(X, y):
    model = XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist"
    )
    model.fit(X, y)
    return model


# ============================================================
# 6. COMPUTE SHAP VALUES
# ============================================================
def compute_skill_shap_values(model, X, skill_count):
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    shap_values = explainer.shap_values(X)

    # skills = всі фічі, бо у нас N=fixed
    skill_shap = shap_values[:, :skill_count]

    return skill_shap.mean(axis=0)


# ============================================================
# 7. UPDATE DB
# ============================================================
def update_skill_values(skill_names, values):
    load_dotenv()
    conn = psycopg2.connect(
        host=os.getenv("DB_HOST"),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        port=os.getenv("DB_PORT")
    )
    cur = conn.cursor()

    for skill, val in zip(skill_names, values):
        cur.execute("""
            UPDATE skill_stats
            SET value = %s
            WHERE skill_name = %s;
        """, (float(val), skill))

    conn.commit()
    conn.close()


# ============================================================
# MAIN
# ============================================================
def main():
    print("📥 Loading data...")
    df, top_skills = load_data()

    print("📊 Building skills matrix...")
    X = build_skill_matrix(df, top_skills)

    y = df["salary_average"].astype(float)

    print("🚀 Training XGBoost model (skills only)...")
    model = train_model(X, y)

    print("📈 Computing SHAP contributions...")
    values = compute_skill_shap_values(model, X, len(top_skills))

    print("💾 Updating database...")
    update_skill_values(top_skills, values)

    print("🔥 TOP 20 most valuable skills:")
    for skill, val in sorted(zip(top_skills, values), key=lambda x: x[1], reverse=True)[:20]:
        print(f"{skill:20s} | {val:.2f}")

    print("✅ Done.")


if __name__ == "__main__":
    main()
