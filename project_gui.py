"""
career_recommendation_app.py
------------------------------
AI-Powered Career Recommendation System — ONE combined file.
Backend (data generation, preprocessing, classification, recommendation)
+ Frontend (CustomTkinter full-screen, 3-slide GUI) in a single script.

Slides:
    1. Project name, purpose and need
    2. All questions used for the calculation
    3. Results + observations on the answers

Run:
    pip install pandas numpy scikit-learn matplotlib joblib customtkinter
    python career_recommendation_app.py

Window opens at the same size as the screen (Spyder: press F5 to run).
Keys:  F11 = true full screen   |   Esc = back to screen-sized window
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # avoids clashes with Spyder's inline backend / Tk
import matplotlib.pyplot as plt
import joblib
import tkinter as tk
import customtkinter as ctk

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

# Theme
BG_COLOR = "#0b0717"
BG_SOFT = "#120c26"
CARD_COLOR = "#1c1530"
CARD_LIGHT = "#271d42"
ACCENT_VIOLET = "#7c4dff"
ACCENT_CYAN = "#00e5c3"
ACCENT_PINK = "#ff6fa5"
ACCENT_AMBER = "#ffb84d"
TEXT_MUTED = "#a9a3c2"
FONT = "Segoe UI"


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


def level_color(value, maximum=10):
    ratio = value / maximum
    if ratio >= 0.7:
        return ACCENT_CYAN
    if ratio >= 0.4:
        return ACCENT_VIOLET
    return ACCENT_PINK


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
# FRONTEND — CustomTkinter full-screen slide GUI
# =====================================================================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")


def screen_size_geometry(root):
    """Set window to exactly the screen size (bypasses CTk DPI scaling)."""
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    tk.Tk.geometry(root, f"{sw}x{sh}+0+0")


def fit_to_screen(root):
    """Make the window the same size as the screen."""
    try:
        root.attributes("-fullscreen", False)
    except Exception:
        pass
    screen_size_geometry(root)
    try:
        root.state("zoomed")            # Windows: fills the screen
    except Exception:
        try:
            root.attributes("-zoomed", True)   # Linux
        except Exception:
            pass


class CareerGUIApp(ctk.CTk):
    STEP_NAMES = ["Overview", "Questions", "Observations"]

    def __init__(self):
        super().__init__()
        self.title("AI Career Recommendation System")
        self.configure(fg_color=BG_COLOR)
        self.is_fullscreen = False
        screen_size_geometry(self)
        self.after(300, lambda: fit_to_screen(self))
        self.bind("<Escape>", lambda e: self._set_fullscreen(False))
        self.bind("<F11>", lambda e: self._set_fullscreen(not self.is_fullscreen))

        self.model = None
        self.scaler = None
        self.feature_names = None
        self.current_slide = 0

        self.answers = {
            "age": 17, "grade_level": 11, "favorite_subject": "Math",
            "math_skill": 5, "programming_skill": 5, "logical_reasoning": 5,
            "creativity_skill": 5, "art_interest": 5, "communication_skill": 5,
            "empathy_skill": 5, "leadership_skill": 5,
            "science_interest": 5, "business_interest": 5, "gpa": 7.0,
        }

        self._build_shell()
        self._build_slides()
        self.show_slide(0)
        self.after(200, self._load_model)

    # ------------------------------------------------------------
    def _set_fullscreen(self, value):
        self.is_fullscreen = value
        if value:
            self.attributes("-fullscreen", True)
        else:
            fit_to_screen(self)

    def _load_model(self):
        self.model, self.scaler, self.feature_names = load_or_train_model(
            status_callback=self._set_status
        )

    def _set_status(self, msg):
        self.status_label.configure(text=msg)
        self.update()

    def _animate_bar(self, bar, target, cur=0.0):
        try:
            cur = min(cur + max(target, 0.02) / 22, target)
            bar.set(cur)
            if cur < target:
                self.after(14, lambda: self._animate_bar(bar, target, cur))
        except Exception:
            pass

    # ------------------------------------------------------------
    # Shell: header (brand + stepper + exit), content, footer
    # ------------------------------------------------------------
    def _build_shell(self):
        self.header = ctk.CTkFrame(self, fg_color=BG_SOFT, corner_radius=0, height=70)
        self.header.pack(fill="x")
        self.header.pack_propagate(False)

        ctk.CTkLabel(
            self.header, text="🎓  CareerAI", font=(FONT, 22, "bold"), text_color="white"
        ).pack(side="left", padx=35)

        ctk.CTkButton(
            self.header, text="✕  Exit", width=90, height=36, corner_radius=18,
            fg_color=CARD_COLOR, hover_color=ACCENT_PINK, text_color="white",
            command=self.destroy,
        ).pack(side="right", padx=30)

        self.stepper = ctk.CTkFrame(self.header, fg_color="transparent")
        self.stepper.place(relx=0.5, rely=0.5, anchor="center")
        self.step_pills = []
        for i, name in enumerate(self.STEP_NAMES):
            pill = ctk.CTkLabel(
                self.stepper, text=f"  {i + 1}   {name}  ", font=(FONT, 14, "bold"),
                corner_radius=18, height=36, fg_color=CARD_COLOR, text_color=TEXT_MUTED,
            )
            pill.grid(row=0, column=2 * i, padx=4)
            self.step_pills.append(pill)
            if i < len(self.STEP_NAMES) - 1:
                ctk.CTkLabel(self.stepper, text="━━", text_color=CARD_LIGHT,
                             font=(FONT, 12)).grid(row=0, column=2 * i + 1)

        self.footer = ctk.CTkFrame(self, fg_color=BG_SOFT, corner_radius=0, height=76)
        self.footer.pack(side="bottom", fill="x")
        self.footer.pack_propagate(False)

        self.back_btn = ctk.CTkButton(
            self.footer, text="◀  Back", width=140, height=44, corner_radius=22,
            font=(FONT, 15, "bold"), fg_color=CARD_COLOR, hover_color=CARD_LIGHT,
            command=self.go_back,
        )
        self.back_btn.pack(side="left", padx=35, pady=16)

        self.next_btn = ctk.CTkButton(
            self.footer, text="Next  ▶", width=210, height=44, corner_radius=22,
            font=(FONT, 15, "bold"), fg_color=ACCENT_VIOLET, hover_color="#6a3fe0",
            command=self.go_next,
        )
        self.next_btn.pack(side="right", padx=35, pady=16)

        self.status_label = ctk.CTkLabel(self.footer, text="", text_color=TEXT_MUTED, font=(FONT, 12))
        self.status_label.pack(side="right", padx=10)

        self.content_area = ctk.CTkFrame(self, fg_color=BG_COLOR, corner_radius=0)
        self.content_area.pack(fill="both", expand=True)

    def _card(self, parent, color=CARD_COLOR, radius=20):
        return ctk.CTkFrame(parent, fg_color=color, corner_radius=radius)

    def _build_slides(self):
        self.slides = [
            self._build_intro_slide(),
            self._build_questions_slide(),
            self._build_results_slide(),
        ]
        for slide in self.slides:
            slide.place(relx=0, rely=0, relwidth=1, relheight=1)

    # ------------------------------------------------------------
    # SLIDE 1 — Project name, purpose and need
    # ------------------------------------------------------------
    def _build_intro_slide(self):
        frame = ctk.CTkFrame(self.content_area, fg_color=BG_COLOR, corner_radius=0)

        hero = ctk.CTkFrame(frame, fg_color="transparent")
        hero.pack(fill="x", pady=(40, 10))

        ctk.CTkLabel(
            hero, text="  MACHINE LEARNING PROJECT  ", font=(FONT, 12, "bold"),
            fg_color=CARD_LIGHT, text_color=ACCENT_CYAN, corner_radius=14, height=28,
        ).pack(pady=(0, 18))

        ctk.CTkLabel(
            hero, text="AI-Powered Career", font=(FONT, 54, "bold"), text_color="white"
        ).pack()
        ctk.CTkLabel(
            hero, text="Recommendation System", font=(FONT, 54, "bold"), text_color=ACCENT_VIOLET
        ).pack()
        ctk.CTkLabel(
            hero, text="Discover the career that fits your skills, interests and personality.",
            font=(FONT, 18), text_color=TEXT_MUTED,
        ).pack(pady=(14, 0))

        cards = ctk.CTkFrame(frame, fg_color="transparent")
        cards.pack(fill="both", expand=True, padx=70, pady=25)
        for c in range(3):
            cards.grid_columnconfigure(c, weight=1, uniform="intro")
        cards.grid_rowconfigure(0, weight=1)

        info = [
            ("🎯", "Purpose", ACCENT_CYAN,
             "To help students identify the careers that best match their abilities. "
             "A trained machine-learning model analyzes skills, interests and academic "
             "performance, then recommends the top 3 best-fit careers with a "
             "match percentage for each."),
            ("💡", "The Need", ACCENT_PINK,
             "Many students choose a career without objective, personalized guidance — "
             "relying on peer pressure, trends or guesswork. A data-driven recommendation "
             "reduces the risk of a mismatch and helps students plan their studies "
             "with clarity and confidence."),
            ("⚙️", "How It Works", ACCENT_VIOLET,
             "1. You answer a short set of questions.\n"
             "2. Derived aptitude scores are computed from your answers.\n"
             "3. A classifier (Logistic Regression / Random Forest) predicts career "
             "probabilities.\n"
             "4. You get ranked matches and observations on your profile."),
        ]
        for col, (icon, title, color, text) in enumerate(info):
            card = self._card(cards, radius=22)
            card.grid(row=0, column=col, sticky="nsew", padx=14)
            ctk.CTkFrame(card, fg_color=color, height=5, corner_radius=3).pack(fill="x", padx=30, pady=(22, 0))
            ctk.CTkLabel(card, text=icon, font=(FONT, 40)).pack(pady=(18, 4))
            ctk.CTkLabel(card, text=title, font=(FONT, 24, "bold"), text_color=color).pack()
            ctk.CTkLabel(
                card, text=text, font=(FONT, 15), text_color="#d8d3ee",
                wraplength=380, justify="left",
            ).pack(padx=28, pady=(14, 24), anchor="n")

        chips = ctk.CTkFrame(frame, fg_color="transparent")
        chips.pack(pady=(0, 10))
        for text in ["🧠 8 careers", "📋 14 questions", "🔢 5 derived aptitudes", "🐍 Python · scikit-learn · CustomTkinter"]:
            ctk.CTkLabel(
                chips, text=f"  {text}  ", font=(FONT, 13, "bold"), text_color="white",
                fg_color=CARD_LIGHT, corner_radius=16, height=32,
            ).pack(side="left", padx=6)

        ctk.CTkButton(
            frame, text="🚀  Get Started", width=260, height=52, corner_radius=26,
            font=(FONT, 18, "bold"), fg_color=ACCENT_CYAN, hover_color="#00c4a7",
            text_color="#0b0717", command=self.go_next,
        ).pack(pady=(10, 25))
        return frame

    # ------------------------------------------------------------
    # SLIDE 2 — All questions used for the calculation
    # ------------------------------------------------------------
    def _build_questions_slide(self):
        frame = ctk.CTkFrame(self.content_area, fg_color=BG_COLOR, corner_radius=0)

        body = ctk.CTkScrollableFrame(
            frame, fg_color=BG_COLOR, corner_radius=0,
            scrollbar_button_color=CARD_LIGHT, scrollbar_button_hover_color=ACCENT_VIOLET,
        )
        body.pack(fill="both", expand=True)

        head = ctk.CTkFrame(body, fg_color="transparent")
        head.pack(fill="x", pady=(12, 4))
        ctk.CTkLabel(head, text="📋  Your Profile Questions", font=(FONT, 28, "bold"), text_color="white").pack()
        ctk.CTkLabel(
            head,
            text="All 14 inputs below are used by the model. Rate each skill from 0 (very low) to 10 (excellent).",
            font=(FONT, 15), text_color=TEXT_MUTED,
        ).pack(pady=(4, 0))

        grid = ctk.CTkFrame(body, fg_color="transparent")
        grid.pack(fill="both", expand=True, padx=40, pady=(6, 12))
        for c in range(3):
            grid.grid_columnconfigure(c, weight=1, uniform="q")
        grid.grid_rowconfigure(0, weight=1)

        # ---- Column 1: Basic info ----
        c1 = self._card(grid)
        c1.grid(row=0, column=0, sticky="nsew", padx=12)
        self._section_header(c1, "👤", "Basic Info & Academics", ACCENT_CYAN)

        self._field_label(c1, "1.  Age")
        age_entry = ctk.CTkEntry(c1, width=120, height=38, font=(FONT, 15), fg_color=CARD_LIGHT, border_width=0)
        age_entry.insert(0, str(self.answers["age"]))
        age_entry.pack(padx=28, anchor="w", pady=(0, 6))
        age_entry.bind("<KeyRelease>", lambda e: self._set_age(age_entry))

        self._field_label(c1, "2.  Grade level")
        grade_menu = ctk.CTkOptionMenu(
            c1, values=GRADE_OPTIONS, width=160, height=38, fg_color=ACCENT_VIOLET,
            button_color="#6a3fe0", font=(FONT, 14),
            command=lambda v: self.answers.__setitem__("grade_level", int(v)),
        )
        grade_menu.set(str(self.answers["grade_level"]))
        grade_menu.pack(padx=28, anchor="w", pady=(0, 6))

        self._field_label(c1, "3.  Favorite subject")
        subject_menu = ctk.CTkOptionMenu(
            c1, values=SUBJECT_OPTIONS, width=160, height=38, fg_color=ACCENT_VIOLET,
            button_color="#6a3fe0", font=(FONT, 14),
            command=lambda v: self.answers.__setitem__("favorite_subject", v),
        )
        subject_menu.set(self.answers["favorite_subject"])
        subject_menu.pack(padx=28, anchor="w", pady=(0, 6))

        gpa_head = ctk.CTkFrame(c1, fg_color="transparent")
        gpa_head.pack(fill="x", padx=28, pady=(14, 0))
        ctk.CTkLabel(gpa_head, text="4.  GPA (0 – 10)", font=(FONT, 15, "bold"), text_color="white").pack(side="left")
        gpa_value = ctk.CTkLabel(gpa_head, text=f"{self.answers['gpa']:.1f}", font=(FONT, 16, "bold"), text_color=ACCENT_CYAN)
        gpa_value.pack(side="right")
        gpa_slider = ctk.CTkSlider(
            c1, from_=0, to=10, number_of_steps=100,
            progress_color=ACCENT_CYAN, button_color=ACCENT_VIOLET, button_hover_color="#9d7bff",
            command=lambda v: self._on_gpa_change(v, gpa_value),
        )
        gpa_slider.set(self.answers["gpa"])
        gpa_slider.pack(fill="x", padx=28, pady=(6, 4))
        ctk.CTkLabel(c1, text="Your overall academic performance", font=(FONT, 12), text_color=TEXT_MUTED).pack(padx=28, anchor="w")

        # ---- Column 2: Technical + Interests ----
        c2 = self._card(grid)
        c2.grid(row=0, column=1, sticky="nsew", padx=12)
        self._section_header(c2, "💻", "Technical Skills", ACCENT_VIOLET)
        n = 5
        for key, label, hint in Q_TECH:
            self._slider_row(c2, f"{n}.  {label}", hint, key)
            n += 1
        self._section_header(c2, "🔬", "Interests", ACCENT_AMBER)
        for key, label, hint in Q_INTERESTS:
            self._slider_row(c2, f"{n}.  {label}", hint, key)
            n += 1

        # ---- Column 3: Creative + People ----
        c3 = self._card(grid)
        c3.grid(row=0, column=2, sticky="nsew", padx=12)
        self._section_header(c3, "🎨", "Creative Skills", ACCENT_PINK)
        for key, label, hint in Q_CREATIVE:
            self._slider_row(c3, f"{n}.  {label}", hint, key)
            n += 1
        self._section_header(c3, "🤝", "People Skills", ACCENT_CYAN)
        for key, label, hint in Q_PEOPLE:
            self._slider_row(c3, f"{n}.  {label}", hint, key)
            n += 1

        return frame

    def _section_header(self, parent, icon, title, color):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=28, pady=(14, 6))
        ctk.CTkLabel(row, text=icon, font=(FONT, 22)).pack(side="left")
        ctk.CTkLabel(row, text=f"  {title}", font=(FONT, 19, "bold"), text_color=color).pack(side="left")
        ctk.CTkFrame(parent, fg_color=color, height=2, corner_radius=1).pack(fill="x", padx=28, pady=(0, 4))

    def _field_label(self, parent, text):
        ctk.CTkLabel(parent, text=text, font=(FONT, 14, "bold"), text_color="white").pack(
            padx=28, pady=(8, 2), anchor="w")

    def _slider_row(self, parent, label, hint, key):
        wrap = ctk.CTkFrame(parent, fg_color="transparent")
        wrap.pack(fill="x", padx=28, pady=(3, 2))
        top = ctk.CTkFrame(wrap, fg_color="transparent")
        top.pack(fill="x")
        ctk.CTkLabel(top, text=label, font=(FONT, 14, "bold"), text_color="white").pack(side="left")
        value_label = ctk.CTkLabel(top, text=str(self.answers[key]), font=(FONT, 15, "bold"), text_color=ACCENT_CYAN, width=30)
        value_label.pack(side="right")
        slider = ctk.CTkSlider(
            wrap, from_=0, to=10, number_of_steps=10,
            progress_color=ACCENT_CYAN, button_color=ACCENT_VIOLET, button_hover_color="#9d7bff",
            command=lambda v, k=key, lbl=value_label: self._on_skill_change(v, k, lbl),
        )
        slider.set(self.answers[key])
        slider.pack(fill="x", pady=(3, 0))
        ctk.CTkLabel(wrap, text=hint, font=(FONT, 10), text_color=TEXT_MUTED, height=16).pack(anchor="w")

    def _on_gpa_change(self, value, label):
        self.answers["gpa"] = round(float(value), 1)
        label.configure(text=f"{self.answers['gpa']:.1f}")

    def _on_skill_change(self, value, key, label):
        val = round(float(value))
        self.answers[key] = val
        label.configure(text=str(val), text_color=level_color(val))

    def _set_age(self, entry):
        try:
            self.answers["age"] = max(10, min(30, int(entry.get())))
        except ValueError:
            pass

    # ------------------------------------------------------------
    # SLIDE 3 — Results + observations
    # ------------------------------------------------------------
    def _build_results_slide(self):
        frame = ctk.CTkFrame(self.content_area, fg_color=BG_COLOR, corner_radius=0)
        self.results_container = ctk.CTkScrollableFrame(
            frame, fg_color=BG_COLOR, corner_radius=0,
            scrollbar_button_color=CARD_LIGHT, scrollbar_button_hover_color=ACCENT_VIOLET,
        )
        self.results_container.pack(expand=True, fill="both")
        return frame

    def _render_results(self):
        for widget in self.results_container.winfo_children():
            widget.destroy()

        if self.model is None:
            self._load_model()

        ranked = recommend_careers(self.model, self.scaler, self.feature_names, self.answers, top_n=3)
        derived = add_derived_features(pd.DataFrame([self.answers]))[DERIVED_COLS].iloc[0]
        observations = build_observations(self.answers, ranked, derived)

        root = self.results_container

        ctk.CTkLabel(root, text="📊  Your Results & Observations", font=(FONT, 34, "bold"), text_color="white").pack(pady=(24, 2))
        ctk.CTkLabel(root, text="Based on your answers and the trained ML model.",
                     font=(FONT, 15), text_color=TEXT_MUTED).pack(pady=(0, 14))

        grid = ctk.CTkFrame(root, fg_color="transparent")
        grid.pack(fill="both", expand=True, padx=40, pady=(0, 20))
        grid.grid_columnconfigure(0, weight=1, uniform="r")
        grid.grid_columnconfigure(1, weight=1, uniform="r")

        # ---- Top matches ----
        match_card = self._card(grid)
        match_card.grid(row=0, column=0, sticky="nsew", padx=12, pady=10)
        self._section_header(match_card, "🎯", "Top Career Matches", ACCENT_CYAN)

        colors = [ACCENT_CYAN, ACCENT_VIOLET, ACCENT_PINK]
        for i, (career, prob) in enumerate(ranked):
            row = ctk.CTkFrame(match_card, fg_color=CARD_LIGHT if i else "#0f3b3a", corner_radius=14)
            row.pack(fill="x", padx=28, pady=7)
            top = ctk.CTkFrame(row, fg_color="transparent")
            top.pack(fill="x", padx=16, pady=(12, 4))
            title_size = 20 if i == 0 else 16
            ctk.CTkLabel(
                top, text=f"{CAREER_ICONS.get(career, '⭐')}  {i + 1}. {career}",
                font=(FONT, title_size, "bold"), text_color="white",
            ).pack(side="left")
            if i == 0:
                ctk.CTkLabel(top, text=" BEST MATCH ", font=(FONT, 11, "bold"), fg_color=ACCENT_CYAN,
                             text_color="#0b0717", corner_radius=10, height=22).pack(side="left", padx=12)
            ctk.CTkLabel(top, text=f"{prob * 100:.1f}%", font=(FONT, 18, "bold"), text_color=colors[i]).pack(side="right")
            bar = ctk.CTkProgressBar(row, progress_color=colors[i], fg_color=BG_COLOR, height=12)
            bar.set(0)
            bar.pack(fill="x", padx=16, pady=(0, 14))
            self._animate_bar(bar, float(prob))
        ctk.CTkFrame(match_card, fg_color="transparent", height=14).pack()

        # ---- Aptitude profile ----
        apt_card = self._card(grid)
        apt_card.grid(row=0, column=1, sticky="nsew", padx=12, pady=10)
        self._section_header(apt_card, "🧬", "Your Derived Aptitude Profile", ACCENT_VIOLET)

        apt_labels = {
            "technical_aptitude": "Technical aptitude",
            "creative_aptitude": "Creative aptitude",
            "interpersonal_aptitude": "Interpersonal aptitude",
            "analytical_business_aptitude": "Analytical / business aptitude",
        }
        for key, label in apt_labels.items():
            val = float(derived[key])
            row = ctk.CTkFrame(apt_card, fg_color="transparent")
            row.pack(fill="x", padx=28, pady=6)
            top = ctk.CTkFrame(row, fg_color="transparent")
            top.pack(fill="x")
            ctk.CTkLabel(top, text=label, font=(FONT, 14, "bold"), text_color="white").pack(side="left")
            ctk.CTkLabel(top, text=f"{val:.1f} / 10", font=(FONT, 14, "bold"), text_color=level_color(val)).pack(side="right")
            bar = ctk.CTkProgressBar(row, progress_color=level_color(val), fg_color=BG_COLOR, height=10)
            bar.set(0)
            bar.pack(fill="x", pady=(4, 0))
            self._animate_bar(bar, max(0.0, min(val / 10, 1.0)))

        lean = float(derived["stem_vs_arts_lean"])
        lean_text = f"STEM vs Creative lean: {lean:+.1f}  ({'technical' if lean > 0 else 'creative'} side)"
        ctk.CTkLabel(apt_card, text=lean_text, font=(FONT, 13, "italic"), text_color=ACCENT_AMBER).pack(
            padx=28, pady=(12, 18), anchor="w")

        # ---- Observations ----
        obs_card = self._card(grid)
        obs_card.grid(row=1, column=0, sticky="nsew", padx=12, pady=10)
        self._section_header(obs_card, "🔎", "Observations", ACCENT_AMBER)
        for icon, title, text in observations:
            row = ctk.CTkFrame(obs_card, fg_color=CARD_LIGHT, corner_radius=12)
            row.pack(fill="x", padx=28, pady=5)
            ctk.CTkLabel(row, text=icon, font=(FONT, 24), width=50).pack(side="left", padx=(8, 0), pady=10)
            text_box = ctk.CTkFrame(row, fg_color="transparent")
            text_box.pack(side="left", fill="x", expand=True, padx=(4, 14), pady=8)
            ctk.CTkLabel(text_box, text=title, font=(FONT, 14, "bold"), text_color=ACCENT_CYAN).pack(anchor="w")
            ctk.CTkLabel(text_box, text=text, font=(FONT, 13), text_color="#d8d3ee",
                         wraplength=560, justify="left").pack(anchor="w")
        ctk.CTkFrame(obs_card, fg_color="transparent", height=14).pack()

        # ---- Answer snapshot ----
        snap_card = self._card(grid)
        snap_card.grid(row=1, column=1, sticky="nsew", padx=12, pady=10)
        self._section_header(snap_card, "📝", "Your Answers at a Glance", ACCENT_PINK)

        basics = (f"Age {self.answers['age']}   •   Grade {self.answers['grade_level']}   •   "
                  f"Favorite: {self.answers['favorite_subject']}   •   GPA {self.answers['gpa']:.1f}")
        ctk.CTkLabel(snap_card, text=basics, font=(FONT, 13, "bold"), text_color=ACCENT_CYAN).pack(
            padx=28, pady=(0, 8), anchor="w")

        for key, label, _ in ALL_SLIDER_FIELDS:
            val = self.answers[key]
            row = ctk.CTkFrame(snap_card, fg_color="transparent")
            row.pack(fill="x", padx=28, pady=3)
            ctk.CTkLabel(row, text=label, font=(FONT, 13), text_color="white", width=170, anchor="w").pack(side="left")
            bar = ctk.CTkProgressBar(row, progress_color=level_color(val), fg_color=BG_COLOR, height=8)
            bar.set(0)
            bar.pack(side="left", fill="x", expand=True, padx=10)
            self._animate_bar(bar, val / 10)
            tag = "High" if val >= 7 else "Medium" if val >= 4 else "Low"
            ctk.CTkLabel(row, text=f"{val}  {tag}", font=(FONT, 12, "bold"),
                         text_color=level_color(val), width=80, anchor="e").pack(side="right")

        ctk.CTkButton(
            snap_card, text="🔄  Start Over", height=42, corner_radius=21, font=(FONT, 15, "bold"),
            fg_color=ACCENT_VIOLET, hover_color="#6a3fe0", command=self.restart,
        ).pack(pady=(20, 22))

    # ------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------
    def show_slide(self, index):
        self.current_slide = index
        self.slides[index].lift()

        for i, pill in enumerate(self.step_pills):
            if i == index:
                pill.configure(fg_color=ACCENT_VIOLET, text_color="white")
            elif i < index:
                pill.configure(fg_color="#0f3b3a", text_color=ACCENT_CYAN)
            else:
                pill.configure(fg_color=CARD_COLOR, text_color=TEXT_MUTED)

        self.back_btn.configure(state="disabled" if index == 0 else "normal")

        last = len(self.slides) - 1
        if index == last:
            self.next_btn.pack_forget()
        else:
            label = "Analyze My Profile  ▶" if index == 1 else "Next  ▶"
            self.next_btn.configure(text=label)
            self.next_btn.pack(side="right", padx=35, pady=16)

        if index == last:
            self._render_results()

    def go_next(self):
        if self.current_slide < len(self.slides) - 1:
            self.show_slide(self.current_slide + 1)

    def go_back(self):
        if self.current_slide > 0:
            self.show_slide(self.current_slide - 1)

    def restart(self):
        self.show_slide(0)


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":
    try:
        app.destroy()  # close the previous window when re-running in Spyder
    except Exception:
        pass
    app = CareerGUIApp()
    app.mainloop()