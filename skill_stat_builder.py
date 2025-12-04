import os
import psycopg2
import pandas as pd
import ast
from collections import Counter
from dotenv import load_dotenv


# ============================================================
# 1. UNIVERSAL SKILL PARSER
# ============================================================
def parse_skill_list(value):
    if not value:
        return []

    # Якщо вже Python list
    if isinstance(value, list):
        return [str(x).strip() for x in value]

    # Якщо JSON або Python-list-like string
    if isinstance(value, str) and value.startswith("[") and value.endswith("]"):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed]
        except:
            pass

    # Якщо PostgreSQL масив {Python,Django}
    if isinstance(value, str) and value.startswith("{") and value.endswith("}"):
        inner = value[1:-1]
        return [s.strip() for s in inner.split(",") if s.strip()]

    # Якщо просто рядок "Python, Django"
    if isinstance(value, str) and "," in value:
        return [s.strip() for s in value.split(",")]

    # fallback — один скіл
    return [str(value).strip()]


# ============================================================
# 2. REMOVE SOFT SKILLS
# ============================================================
SOFT_SKILLS = {
    "комунікабельність", "стресостійкість", "відповідальність", "активність",
    "пунктуальність", "дисциплінованість", "стабільність", "організованість",
    "уважність", "бажання розвиватися", "креативність", "уміння працювати в команді",
    "робота в команді", "лідерські якості", "мотивація", "ініціативність",
    "самоорганізація", "наполегливість", "швидке навчання", "командна робота",
    "працьовитість"
}


def clean_skill(skill: str):
    if not skill:
        return None

    skill = skill.strip().lower()

    # пропускаємо дуже короткі або некорисні токени
    if len(skill) < 2:
        return None

    # пропускаємо soft skills
    if skill in SOFT_SKILLS:
        return None

    return skill


def clean_skill_list(skills):
    cleaned = []
    for s in skills:
        s_clean = clean_skill(s)
        if s_clean:
            cleaned.append(s_clean)
    return cleaned


# ============================================================
# 3. LOAD DATA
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

    df = pd.read_sql("SELECT job_id, skills FROM jobs", conn)

    conn.close()
    return df


# ============================================================
# 4. COUNT SKILLS
# ============================================================
def count_skills(df):
    all_skills = []

    for raw in df["skills"]:
        parsed = parse_skill_list(raw)
        cleaned = clean_skill_list(parsed)
        all_skills.extend(cleaned)

    return Counter(all_skills)


# ============================================================
# 6. SAVE TOP SKILLS
# ============================================================
def save_top_skills(counter, top_n=300):
    load_dotenv()

    conn = psycopg2.connect(
        host=os.getenv("DB_HOST"),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        port=os.getenv("DB_PORT")
    )
    cur = conn.cursor()

    top = counter.most_common(top_n)

    for skill, cnt in top:
        cur.execute("""
            INSERT INTO skill_stats (skill_name, count, value)
            VALUES (%s, %s, NULL)
            ON CONFLICT (skill_name)
            DO UPDATE SET count = EXCLUDED.count;
        """, (skill, cnt))

    conn.commit()
    cur.close()
    conn.close()

    return top


# ============================================================
# 7. MAIN
# ============================================================
def main():
    print("📥 Loading vacancies...")
    df = load_data()

    print("🧹 Parsing & cleaning skills...")
    counter = count_skills(df)

    print(f"🔎 Unique technical skills found: {len(counter)}")

    print("🏆 Saving top 300 skills...")
    top = save_top_skills(counter, top_n=300)

    print("🔥 TOP 20 SKILLS:")
    for skill, cnt in top[:20]:
        print(f"{skill:20s} | {cnt}")

    print("✅ Done!")


if __name__ == "__main__":
    main()
