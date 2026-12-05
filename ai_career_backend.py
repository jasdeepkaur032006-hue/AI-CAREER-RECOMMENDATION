"""
career_backend_input.py
------------------------
AI-Powered Career Recommendation System - BACKEND with console (number) input.
Data generation, feature engineering, preprocessing, model training/selection,
recommendation and observation text.

Run:
    pip install pandas numpy scikit-learn matplotlib joblib
    python career_backend_input.py

You type numbers for every question; the program calculates and prints the
top 3 careers, your aptitude scores and observations.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # avoids clashes with Spyder's inline backend / Tk
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

# =====================================================================
# CONFIG / PATHS
# =====================================================================

try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:  # running a cell / selection in Spyder
    BASE_DIR = os.getcwd()
OUTPUTS_DIR = os.path.join(BASE_DIR, "career_outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(OUTPUTS_DIR, "career_model.pkl")
SCALER_PATH = os.path.join(OUTPUTS_DIR, "career_scaler.pkl")
FEATURES_PATH = os.path.join(OUTPUTS_DIR, "career_features.pkl")

CATEGORICAL_COLS = ["favorite_subject"]
NUMERIC_COLS = [
    "math_skill", "programming_skill", "communication_skill", "creativity_skill",
    "logical_reasoning", "leadership_skill", "empathy_skill",
    "science_interest", "art_interest", "business_interest", "gpa",
]

CAREERS = [
    "Software Developer", "Data Scientist", "Graphic Designer", "Doctor",
    "Teacher", "Business Analyst", "Mechanical Engineer", "Marketing Specialist",
]

CAREER_PROFILES = {
    "Software Developer":     [9, 10, 5, 5, 9, 4, 3, 5, 3, 3, 8],
    "Data Scientist":         [10, 8, 5, 4, 10, 4, 3, 7, 2, 5, 9],
    "Graphic Designer":       [3, 4, 6, 10, 5, 4, 5, 2, 10, 4, 6],
    "Doctor":                 [7, 2, 7, 3, 8, 6, 10, 9, 2, 2, 9],
    "Teacher":                [5, 2, 10, 6, 6, 7, 9, 5, 5, 3, 7],
    "Business Analyst":       [7, 5, 8, 4, 8, 7, 4, 3, 2, 10, 8],
    "Mechanical Engineer":    [9, 5, 5, 5, 9, 5, 3, 7, 3, 3, 7],
    "Marketing Specialist":   [4, 3, 9, 8, 5, 7, 5, 2, 6, 9, 6],
}

SUBJECT_BY_CAREER = {
    "Software Developer": "Math", "Data Scientist": "Math", "Graphic Designer": "Arts",
    "Doctor": "Science", "Teacher": "Language", "Business Analyst": "Business",
    "Mechanical Engineer": "Math", "Marketing Specialist": "Business",
}

CAREER_ICONS = {
    "Software Developer": "💻", "Data Scientist": "📊", "Graphic Designer": "🎨",
    "Doctor": "🩺", "Teacher": "📚", "Business Analyst": "📈",
    "Mechanical Engineer": "⚙️", "Marketing Specialist": "📣",
}

DERIVED_COLS = [
    "technical_aptitude", "creative_aptitude", "interpersonal_aptitude",
    "analytical_business_aptitude", "stem_vs_arts_lean",
]

SUBJECT_OPTIONS = ["Math", "Science", "Arts", "Business", "Language"]
GRADE_OPTIONS = ["9", "10", "11", "12"]

# (key, label, hint)
Q_TECH = [
    ("math_skill", "Math skill", "Comfort with numbers, algebra, calculations"),
    ("programming_skill", "Programming skill", "Ability to write / understand code"),
    ("logical_reasoning", "Logical reasoning", "Solving puzzles and structured problems"),
]
Q_CREATIVE = [
    ("creativity_skill", "Creativity skill", "Coming up with original ideas"),
    ("art_interest", "Art interest", "Drawing, design, visual expression"),
]
Q_PEOPLE = [
    ("communication_skill", "Communication skill", "Explaining ideas clearly to others"),
    ("empathy_skill", "Empathy skill", "Understanding how others feel"),
    ("leadership_skill", "Leadership skill", "Guiding and motivating a team"),
]
Q_INTERESTS = [
    ("science_interest", "Science interest", "Curiosity about how nature & the body work"),
    ("business_interest", "Business interest", "Markets, money, strategy and selling"),
]
ALL_SLIDER_FIELDS = Q_TECH + Q_CREATIVE + Q_PEOPLE + Q_INTERESTS
SKILL_LABELS = {k: lbl for k, lbl, _ in ALL_SLIDER_FIELDS}


# =====================================================================
# BACKEND — 1. derived features
# =====================================================================


def add_derived_features(df):
    """Compute composite/derived features from the raw skill columns."""
    df = df.copy()
    df["technical_aptitude"] = df[["math_skill", "programming_skill", "logical_reasoning"]].mean(axis=1)
    df["creative_aptitude"] = df[["creativity_skill", "art_interest"]].mean(axis=1)
    df["interpersonal_aptitude"] = df[["communication_skill", "empathy_skill", "leadership_skill"]].mean(axis=1)
    df["analytical_business_aptitude"] = df[["business_interest", "logical_reasoning"]].mean(axis=1)
    df["stem_vs_arts_lean"] = df["technical_aptitude"] - df["creative_aptitude"]
    return df


# =====================================================================
# BACKEND — 2. dataset generation
# =====================================================================


def generate_dataset(n=1500, seed=42):
    rng = np.random.default_rng(seed)
    rows = []

    for _ in range(n):
        true_career = rng.choice(CAREERS)
        profile = np.array(CAREER_PROFILES[true_career], dtype=float)
        noisy_scores = np.clip(profile + rng.normal(0, 1.8, size=len(profile)), 0, 10)

        age = int(rng.integers(16, 19))
        grade_level = int(rng.choice([10, 11, 12]))

        if rng.random() < 0.7:
            favorite_subject = SUBJECT_BY_CAREER[true_career]
        else:
            favorite_subject = rng.choice(["Math", "Science", "Arts", "Business", "Language"])

        row = dict(zip(NUMERIC_COLS, noisy_scores.round(1)))
        row["age"] = age
        row["grade_level"] = grade_level
        row["favorite_subject"] = favorite_subject
        row["recommended_career"] = true_career
        rows.append(row)

    df = pd.DataFrame(rows)
    df = add_derived_features(df)
    cols = (
        ["age", "grade_level"] + NUMERIC_COLS + DERIVED_COLS
        + CATEGORICAL_COLS + ["recommended_career"]
    )
    return df[cols]


# =====================================================================
# BACKEND — 3. preprocessing
# =====================================================================


def encode_features(df):
    return pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True)


def prepare_data(df, test_size=0.2, seed=42):
    df_encoded = encode_features(df)
    feature_cols = [c for c in df_encoded.columns if c != "recommended_career"]

    X = df_encoded[feature_cols]
    y = df_encoded["recommended_career"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols, scaler


# =====================================================================
# BACKEND — 4. classification
# =====================================================================


def train_and_select_best(X_train, X_test, y_train, y_test, verbose=True):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    }

    best_name, best_model, best_f1, best_preds = None, None, -1, None
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")

        if verbose:
            print(f"\n{name}")
            print(f"  Accuracy: {acc:.3f}")
            print(f"  Macro F1: {f1:.3f}")

        if f1 > best_f1:
            best_name, best_model, best_f1, best_preds = name, model, f1, preds

    if verbose:
        print(f"\nBest model selected: {best_name} (macro F1={best_f1:.3f})")
        print(classification_report(y_test, best_preds, zero_division=0))

    return best_name, best_model, best_preds


def plot_feature_importance(model, feature_names, path):
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_).mean(axis=0)
    else:
        return
    fi = pd.Series(importances, index=feature_names).sort_values()
    plt.figure(figsize=(8, 6))
    fi.plot(kind="barh", color="#7c4dff")
    plt.title("Feature Importance - What Drives Career Fit")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion_matrix(y_test, preds, labels, path):
    cm = confusion_matrix(y_test, preds, labels=labels)
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, cmap="Purples")
    plt.colorbar()
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix - Career Classification")
    for i in range(len(labels)):
        for j in range(len(labels)):
            plt.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# =====================================================================
# BACKEND — 5. recommendation
# =====================================================================


def build_feature_row(student_dict, feature_names):
    df = pd.DataFrame([student_dict])
    df = add_derived_features(df)
    df_encoded = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True)
    for col in feature_names:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    return df_encoded[feature_names]


def recommend_careers(model, scaler, feature_names, student_dict, top_n=3):
    row = build_feature_row(student_dict, feature_names)
    row_scaled = scaler.transform(row)
    proba = model.predict_proba(row_scaled)[0]
    classes = model.classes_
    ranked = sorted(zip(classes, proba), key=lambda x: x[1], reverse=True)
    return ranked[:top_n]


def load_or_train_model(status_callback=None):
    """Load cached model artifacts, or train fresh ones and save them.
    status_callback(str) is called with progress messages (used by the GUI)."""
    model_ok = all(os.path.exists(p) for p in [MODEL_PATH, SCALER_PATH, FEATURES_PATH])

    if model_ok:
        if status_callback:
            status_callback("Loading cached model...")
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        feature_names = joblib.load(FEATURES_PATH)
        if status_callback:
            status_callback("Model ready ✓")
        return model, scaler, feature_names

    if status_callback:
        status_callback("No cached model found — training now (a few seconds)...")

    df = generate_dataset()
    X_train, X_test, y_train, y_test, feature_names, scaler = prepare_data(df)
    _, best_model, best_preds = train_and_select_best(X_train, X_test, y_train, y_test, verbose=False)

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(feature_names, FEATURES_PATH)

    plot_feature_importance(best_model, feature_names, os.path.join(OUTPUTS_DIR, "feature_importance.png"))
    plot_confusion_matrix(y_test, best_preds, best_model.classes_, os.path.join(OUTPUTS_DIR, "confusion_matrix.png"))

    if status_callback:
        status_callback("Model trained and cached ✓")

    return best_model, scaler, feature_names


# =====================================================================
# BACKEND — 6. observations on the student's answers
# =====================================================================


def build_observations(answers, ranked, derived):
    """Return a list of (icon, title, text) observations based on the answers."""
    obs = []
    skills = {k: answers[k] for k, _, _ in ALL_SLIDER_FIELDS}
    ordered = sorted(skills.items(), key=lambda kv: kv[1], reverse=True)

    top_names = ", ".join(f"{SKILL_LABELS[k]} ({v})" for k, v in ordered[:3])
    obs.append(("💪", "Strongest areas", f"Your highest-rated answers are {top_names}."))

    low_names = ", ".join(f"{SKILL_LABELS[k]} ({v})" for k, v in ordered[-2:])
    obs.append(("🌱", "Room to grow", f"Your lowest-rated answers are {low_names}. "
                                      "These are good areas to build if a related career interests you."))

    lean = float(derived["stem_vs_arts_lean"])
    if lean > 1.5:
        lean_text = (f"Your technical aptitude is {lean:.1f} points above your creative aptitude — "
                     "you lean towards analytical, STEM-style work.")
    elif lean < -1.5:
        lean_text = (f"Your creative aptitude is {abs(lean):.1f} points above your technical aptitude — "
                     "you lean towards creative, design-oriented work.")
    else:
        lean_text = "Your technical and creative aptitudes are well balanced, keeping many paths open."
    obs.append(("⚖️", "STEM vs Creative lean", lean_text))

    if float(derived["interpersonal_aptitude"]) >= 7:
        obs.append(("🤝", "People skills", "High communication, empathy and leadership scores suggest "
                                           "you would thrive in roles that involve working with people."))
    elif float(derived["interpersonal_aptitude"]) < 4:
        obs.append(("🤝", "People skills", "Interpersonal scores are on the lower side — roles with "
                                           "independent, focused work may suit you better."))

    gpa = answers["gpa"]
    if gpa >= 8:
        gpa_text = f"A GPA of {gpa:.1f} is excellent and supports competitive, study-intensive careers."
    elif gpa >= 6:
        gpa_text = f"A GPA of {gpa:.1f} is solid; steady effort can open most of the recommended paths."
    else:
        gpa_text = f"A GPA of {gpa:.1f} has room to improve; consistent study will widen your options."
    obs.append(("🎓", "Academic standing", gpa_text))

    best_career, best_prob = ranked[0]
    expected = SUBJECT_BY_CAREER.get(best_career)
    if expected == answers["favorite_subject"]:
        obs.append(("✅", "Subject alignment", f"Your favorite subject ({expected}) matches the usual "
                                              f"background of a {best_career}."))
    else:
        obs.append(("🔍", "Subject alignment", f"A {best_career} often favors {expected}, while your favorite "
                                              f"is {answers['favorite_subject']} — worth exploring the connection."))

    if len(ranked) > 1:
        gap = best_prob - ranked[1][1]
        if gap > 0.25:
            conf = f"{best_career} is a clear leader, ahead of the next option by {gap*100:.0f} points."
        else:
            conf = (f"{best_career} and {ranked[1][0]} are close ({gap*100:.0f}-point gap) — "
                    "consider exploring both before deciding.")
        obs.append(("🎯", "Match confidence", conf))

    return obs


# =====================================================================
# CONSOLE INPUT
# =====================================================================


def ask_number(prompt, low, high, cast=int):
    """Keep asking until the user types a number between low and high."""
    while True:
        raw = input(prompt).strip()
        try:
            value = cast(raw)
        except ValueError:
            print(f"  Please enter a number between {low} and {high}.")
            continue
        if low <= value <= high:
            return value
        print(f"  Please enter a number between {low} and {high}.")


def collect_answers():
    print("\n" + "=" * 60)
    print("  AI CAREER RECOMMENDATION SYSTEM")
    print("=" * 60)
    print("Answer each question with a number.\n")

    answers = {}
    answers["age"] = ask_number("1. Age (10-30): ", 10, 30)
    answers["grade_level"] = ask_number("2. Grade level (9-12): ", 9, 12)

    print("3. Favorite subject:")
    for i, subject in enumerate(SUBJECT_OPTIONS, 1):
        print(f"     {i} = {subject}")
    choice = ask_number(f"   Enter 1-{len(SUBJECT_OPTIONS)}: ", 1, len(SUBJECT_OPTIONS))
    answers["favorite_subject"] = SUBJECT_OPTIONS[choice - 1]

    answers["gpa"] = ask_number("4. GPA (0-10, decimals allowed): ", 0, 10, float)

    print("\nRate each skill from 0 (very low) to 10 (excellent):")
    n = 5
    for key, label, hint in ALL_SLIDER_FIELDS:
        answers[key] = ask_number(f"{n}. {label} - {hint}: ", 0, 10)
        n += 1
    return answers


def bar(value, maximum=10, width=20):
    filled = int(round(width * value / maximum))
    return "#" * filled + "-" * (width - filled)


def show_results(model, scaler, feature_names, answers):
    ranked = recommend_careers(model, scaler, feature_names, answers, top_n=3)
    derived = add_derived_features(pd.DataFrame([answers]))[DERIVED_COLS].iloc[0]

    print("\n" + "=" * 60)
    print("  YOUR TOP 3 CAREER MATCHES")
    print("=" * 60)
    for i, (career, prob) in enumerate(ranked, 1):
        print(f"  {i}. {career:<22} {prob * 100:5.1f}%  [{bar(prob, 1)}]")

    print("\n" + "-" * 60)
    print("  YOUR APTITUDE PROFILE (0-10)")
    print("-" * 60)
    labels = {
        "technical_aptitude": "Technical",
        "creative_aptitude": "Creative",
        "interpersonal_aptitude": "Interpersonal",
        "analytical_business_aptitude": "Analytical/Business",
    }
    for key, label in labels.items():
        print(f"  {label:<20} {derived[key]:4.1f}  [{bar(derived[key])}]")
    print(f"  {'STEM vs Creative lean':<20} {derived['stem_vs_arts_lean']:+.1f}")

    print("\n" + "-" * 60)
    print("  OBSERVATIONS")
    print("-" * 60)
    for _, title, text in build_observations(answers, ranked, derived):
        print(f"  * {title}: {text}")
    print("=" * 60)


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":
    model, scaler, feature_names = load_or_train_model(status_callback=print)
    while True:
        answers = collect_answers()
        show_results(model, scaler, feature_names, answers)
        again = input("\nTry again with new answers? (y/n): ").strip().lower()
        if again != "y":
            print("Goodbye!")
            break