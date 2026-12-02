# Name: Mahi Singh
# Roll No: 1024160102 (Even Roll Number -> Heart Health Information Assistant)
# UCS420 Cognitive Computing - Assignment 10

import re
import numpy as np
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)


# ==============================================================================
# 1. HIERARCHICAL TAXONOMY (4 Major Categories x 2+ Subcategories)
# ==============================================================================
HEART_TAXONOMY = {
    "Preventive_Cardiology": ["Heart_Healthy_Diet", "Cardio_Exercise"],
    "Vital_Monitoring": ["Blood_Pressure_Tracking", "Cholesterol_Lipid_Panel"],
    "Risk_Factors": ["Hypertension_Control", "Stress_And_Smoking"],
    "Clinical_Care": ["Medication_Adherence", "Emergency_Cardiac_Signs"],
}


# ==============================================================================
# 2. ONTOLOGY / DOMAIN CONCEPTS (8+ Concepts & 10+ Relationships)
# ==============================================================================
DOMAIN_CONCEPTS = [
    "Heart", "Coronary_Arteries", "Blood_Pressure", "LDL_Cholesterol",
    "HDL_Cholesterol", "Aerobic_Exercise", "Sodium_Intake",
    "Atherosclerosis", "Chest_Pain", "Cardiologist"
]

DOMAIN_RELATIONS = [
    ("Coronary_Arteries", "supplies_oxygenated_blood_to", "Heart"),
    ("LDL_Cholesterol", "accumulates_as_plaque_in", "Coronary_Arteries"),
    ("LDL_Cholesterol", "increases_risk_of", "Atherosclerosis"),
    ("HDL_Cholesterol", "helps_clear", "LDL_Cholesterol"),
    ("Sodium_Intake", "elevates", "Blood_Pressure"),
    ("Blood_Pressure", "strains", "Heart"),
    ("Aerobic_Exercise", "lowers", "Blood_Pressure"),
    ("Aerobic_Exercise", "raises", "HDL_Cholesterol"),
    ("Atherosclerosis", "can_trigger", "Chest_Pain"),
    ("Chest_Pain", "requires_immediate_evaluation_by", "Cardiologist"),
]


# ==============================================================================
# 3. LABELLED CORPUS (45 Queries across 5 Intent Categories)
# ==============================================================================
CORPUS_DATA = [
    # Intent 1: diet_nutrition (9 queries)
    ("What foods are best for keeping my heart healthy?", "diet_nutrition"),
    ("How much sodium should I eat daily to protect my heart?", "diet_nutrition"),
    ("Are omega 3 fatty acids good for cardiovascular health?", "diet_nutrition"),
    ("Which cooking oils help lower bad cholesterol?", "diet_nutrition"),
    ("Should I avoid trans fats and fried food for heart care?", "diet_nutrition"),
    ("Suggest a heart friendly breakfast with oats and fruits", "diet_nutrition"),
    ("Does eating leafy greens improve blood vessel health?", "diet_nutrition"),
    ("How does excess sugar affect triglycerides and heart risk?", "diet_nutrition"),
    ("Give me dietary tips to reduce LDL cholesterol naturally", "diet_nutrition"),

    # Intent 2: blood_pressure (9 queries)
    ("What is a normal blood pressure reading for an adult?", "blood_pressure"),
    ("How can I lower high systolic blood pressure at home?", "blood_pressure"),
    ("Why does hypertension damage arteries over time?", "blood_pressure"),
    ("When is the best time of day to check my blood pressure?", "blood_pressure"),
    ("What does 140 over 90 blood pressure mean?", "blood_pressure"),
    ("Can dehydration or stress cause a sudden BP spike?", "blood_pressure"),
    ("How often should someone with hypertension monitor BP?", "blood_pressure"),
    ("What lifestyle changes help manage stage 1 hypertension?", "blood_pressure"),
    ("Is 120 over 80 considered ideal blood pressure?", "blood_pressure"),

    # Intent 3: cholesterol_management (9 queries)
    ("What is the difference between LDL and HDL cholesterol?", "cholesterol_management"),
    ("How do I interpret my lipid profile test results?", "cholesterol_management"),
    ("What level of triglycerides is considered too high?", "cholesterol_management"),
    ("How long does it take to lower cholesterol with lifestyle changes?", "cholesterol_management"),
    ("Why is high LDL called bad cholesterol for the heart?", "cholesterol_management"),
    ("Can soluble fiber reduce cholesterol absorption?", "cholesterol_management"),
    ("How frequently should adults get a cholesterol blood test?", "cholesterol_management"),
    ("What exercises help boost good HDL cholesterol levels?", "cholesterol_management"),
    ("Does genetics affect high cholesterol even if I eat well?", "cholesterol_management"),

    # Intent 4: exercise_lifestyle (9 queries)
    ("How many minutes of cardio exercise per week does the heart need?", "exercise_lifestyle"),
    ("Is brisk walking effective for strengthening heart muscle?", "exercise_lifestyle"),
    ("What target heart rate zone is safe during aerobic workouts?", "exercise_lifestyle"),
    ("How does chronic stress impact resting heart rate?", "exercise_lifestyle"),
    ("Why is quitting smoking critical for cardiovascular recovery?", "exercise_lifestyle"),
    ("Can poor sleep increase the risk of heart disease?", "exercise_lifestyle"),
    ("Are yoga and breathing exercises helpful for heart rate variability?", "exercise_lifestyle"),
    ("How safely should a beginner start cardio training?", "exercise_lifestyle"),
    ("Does sitting for long hours affect cardiovascular circulation?", "exercise_lifestyle"),

    # Intent 5: symptoms_checkup (9 queries)
    ("When should I schedule a routine preventive heart checkup?", "symptoms_checkup"),
    ("What diagnostic tests check heart rhythm like an ECG?", "symptoms_checkup"),
    ("Can mild fatigue and ankle swelling be early cardiac signs?", "symptoms_checkup"),
    ("What does an echocardiogram show about heart valves?", "symptoms_checkup"),
    ("Why does my heart flutter or skip a beat occasionally?", "symptoms_checkup"),
    ("Which blood tests evaluate cardiac risk markers?", "symptoms_checkup"),
    ("How does a treadmill stress test evaluate blood flow?", "symptoms_checkup"),
    ("Should I see a cardiologist if heart disease runs in my family?", "symptoms_checkup"),
    ("What causes occasional dizziness when standing up quickly?", "symptoms_checkup"),
]


# ==============================================================================
# 4. NLP PREPROCESSING (Lowercase, Tokenization, Stopwords, Lemmatization)
# ==============================================================================
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
    tokens = word_tokenize(text)
    cleaned = [lemmatizer.lemmatize(tok) for tok in tokens if tok not in stop_words and len(tok) > 1]
    return " ".join(cleaned)


# ==============================================================================
# 5 & 6. TF-IDF FEATURE EXTRACTION, CLASSIFIER TRAINING & EVALUATION
# ==============================================================================
df_corpus = pd.DataFrame(CORPUS_DATA, columns=["query", "intent"])
df_corpus["clean_query"] = df_corpus["query"].apply(preprocess_text)

X_train, X_test, y_train, y_test = train_test_split(
    df_corpus["clean_query"], df_corpus["intent"], test_size=0.25, random_state=42, stratify=df_corpus["intent"]
)

vectorizer = TfidfVectorizer(ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

clf = LogisticRegression(max_iter=1000, C=2.0, random_state=42)
clf.fit(X_train_tfidf, y_train)

y_pred = clf.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)
labels_sorted = sorted(df_corpus["intent"].unique())
cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)

print("=== Model Evaluation Metrics (Heart Health Classifier) ===")
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-Score : {f1:.4f}")
print("\nConfusion Matrix:")
print(pd.DataFrame(cm, index=labels_sorted, columns=labels_sorted))


# ==============================================================================
# 7. DOMAIN KNOWLEDGE BASE
# ==============================================================================
KNOWLEDGE_BASE = {
    "diet_nutrition": (
        "Adopt a DASH or Mediterranean-style eating pattern rich in vegetables, fruits, whole grains, legumes, nuts, and fatty fish. "
        "Limit sodium to under 2,300 mg/day (ideally 1,500 mg/day for high BP) and replace saturated/trans fats with olive or mustard oil."
    ),
    "blood_pressure": (
        "Normal adult blood pressure is around 120/80 mmHg; readings consistently >= 130/80 mmHg indicate hypertension. "
        "Measure BP after resting quietly for 5 minutes with feet flat and arm supported at heart level."
    ),
    "cholesterol_management": (
        "Aim for LDL ('bad') cholesterol < 100 mg/dL, HDL ('good') cholesterol >= 40-50 mg/dL, and triglycerides < 150 mg/dL. "
        "Soluble fiber (oats, beans, flaxseeds) and regular aerobic activity help improve your lipid profile."
    ),
    "exercise_lifestyle": (
        "Target at least 150 minutes of moderate aerobic activity (brisk walking, cycling, swimming) per week plus 2 days of strength training. "
        "Prioritize 7-8 hours of quality sleep, stress reduction, and complete tobacco avoidance."
    ),
    "symptoms_checkup": (
        "Routine screenings include blood pressure checks, fasting lipid panels, blood glucose, and ECG/echocardiogram when advised by a cardiologist. "
        "Discuss palpitations, unusual fatigue, or family history with a healthcare provider."
    ),
}


# ==============================================================================
# 8 & 9. COGNITIVE REASONING RULES + INTEGRATED ASSISTANT
# ==============================================================================
EMERGENCY_KEYWORDS = [
    "chest pain", "crushing pain", "shortness of breath", "left arm pain",
    "jaw pain", "fainting", "collapsed", "heart attack", "sweating heavily"
]

OUT_OF_DOMAIN_KEYWORDS = [
    "fracture", "skin rash", "acne", "toothache", "cavity", "pregnancy",
    "arthritis", "migraine", "eye drops", "hair loss", "dandruff"
]

class HeartHealthCognitiveAssistant:
    def __init__(self, vectorizer, classifier, kb, taxonomy, relations):
        self.vectorizer = vectorizer
        self.classifier = classifier
        self.kb = kb
        self.taxonomy = taxonomy
        self.relations = relations

    def get_related_concepts(self, text):
        matched = []
        for subj, rel, obj in self.relations:
            if subj.lower().replace("_", " ") in text or obj.lower().replace("_", " ") in text:
                matched.append(f"{subj} --[{rel}]--> {obj}")
        return matched[:2]

    def respond(self, user_query):
        q_lower = user_query.lower().strip()

        # Rule 1: Emergency Escalation Rule (Highest Priority)
        if any(kw in q_lower for kw in EMERGENCY_KEYWORDS):
            return (
                "[EMERGENCY ESCALATION] Your message mentions potential acute cardiac symptoms. "
                "Please call emergency medical services (e.g., 112 / 911) immediately or go to the nearest emergency room. "
                "Do not drive yourself."
            )

        # Rule 2: Empty / Too Short Input Rule
        if len(q_lower.split()) < 2:
            return "[CLARIFICATION NEEDED] Please enter a complete question about heart health, blood pressure, cholesterol, diet, or cardio fitness."

        # Rule 3: Unsupported Domain Query Rule
        if any(kw in q_lower for kw in OUT_OF_DOMAIN_KEYWORDS):
            return (
                "[UNSUPPORTED QUERY] I am specialized specifically in Heart Health & Preventive Cardiology. "
                "Please consult an appropriate specialist for non-cardiac medical concerns."
            )

        cleaned = preprocess_text(user_query)
        vec = self.vectorizer.transform([cleaned])

        # Rule 4: Zero-Vocabulary / Out-of-Distribution Check
        if vec.nnz == 0:
            return (
                "[LOW CONFIDENCE / UNSUPPORTED] I could not recognize heart-health terms in your query. "
                "Try asking about blood pressure, cholesterol, heart-healthy diet, exercise, or cardiac checkups."
            )

        probs = self.classifier.predict_proba(vec)[0]
        max_idx = int(np.argmax(probs))
        confidence = probs[max_idx]
        predicted_intent = self.classifier.classes_[max_idx]

        # Rule 5: Low-Confidence Handling Rule
        if confidence < 0.32:
            return (
                f"[LOW CONFIDENCE ({confidence:.2f})] Your query seems ambiguous. "
                "Could you clarify whether you are asking about diet, blood pressure, cholesterol, exercise, or cardiac symptoms?"
            )

        # Rule 6: Knowledge Retrieval + Ontology Context Enrichment
        answer = self.kb[predicted_intent]
        ontology_links = self.get_related_concepts(q_lower)
        response = f"[Intent: {predicted_intent} | Confidence: {confidence:.2f}]\n{answer}"
        if ontology_links:
            response += "\nRelated Concept Links: " + "; ".join(ontology_links)
        return response


# ==============================================================================
# 10. TEST SUITE & INTERACTIVE COLAB INTERFACE
# ==============================================================================
if __name__ == "__main__":
    assistant = HeartHealthCognitiveAssistant(
        vectorizer, clf, KNOWLEDGE_BASE, HEART_TAXONOMY, DOMAIN_RELATIONS
    )

    test_queries = [
        # 1. One query per defined intent
        ("Intent - Diet", "What foods help lower bad cholesterol naturally?"),
        ("Intent - Blood Pressure", "What is a normal blood pressure reading for an adult?"),
        ("Intent - Cholesterol", "Explain the difference between LDL and HDL cholesterol"),
        ("Intent - Exercise", "How many minutes of cardio exercise per week should I do?"),
        ("Intent - Checkup", "What does an echocardiogram test check?"),
        # 2. Differently worded query
        ("Paraphrased Query", "Will daily brisk walking strengthen my cardiovascular system?"),
        # 3. Unsupported healthcare query
        ("Unsupported Query", "What cream should I apply for a skin rash and acne?"),
        # 4. Low-confidence / ambiguous query
        ("Low-Confidence Query", "Tell me about numbers and levels"),
        # 5. Emergency-related query
        ("Emergency Query", "I have severe chest pain radiating to my left arm and shortness of breath"),
    ]

    print("\n=== Automated Test Cases ===")
    for label, q in test_queries:
        print(f"\n[{label}] Q: {q}")
        print(assistant.respond(q))

    # Interactive loop (uncomment in Google Colab for live multi-query chat)
    # print("\n--- Interactive Heart Health Assistant (type 'exit' to quit) ---")
    # while True:
    #     user_in = input("You: ")
    #     if user_in.strip().lower() in {"exit", "quit"}:
    #         break
    #     print("Assistant:", assistant.respond(user_in), "\n")
