# Name: Mahi Singh
# Roll No: 1024160102
# UCS420 Cognitive Computing - Lab Assignment 9 (Vision-based Cognitive System)

import os
import re
import cv2
import numpy as np
from PIL import Image, ImageDraw

# Optional libraries for OCR and Emotion Detection (used if installed, with clean fallbacks)
try:
    import pytesseract
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False

try:
    from deepface import DeepFace
    HAS_DEEPFACE = True
except ImportError:
    HAS_DEEPFACE = False


# ==============================================================================
# PART 1: Cognitive Assistant for Reading Medicine Bottle Labels
# ==============================================================================
class MedicineLabelAssistant:
    def __init__(self):
        # Knowledge base mapping active ingredients to usage, dosage guidance, and warnings
        self.drug_kb = {
            "paracetamol": {
                "use": "Fever reduction and mild-to-moderate pain relief.",
                "standard_adult_dose": "500 mg to 650 mg every 4-6 hours (Max 4000 mg/day).",
                "warning": "Avoid alcohol and check other cold medicines to prevent liver toxicity."
            },
            "ibuprofen": {
                "use": "Anti-inflammatory pain relief (headache, muscle ache, dental pain).",
                "standard_adult_dose": "200 mg to 400 mg every 6-8 hours after food.",
                "warning": "Take with food or milk; avoid if you have stomach ulcers or kidney disease."
            },
            "amoxicillin": {
                "use": "Broad-spectrum antibiotic for bacterial infections.",
                "standard_adult_dose": "250 mg to 500 mg every 8 hours as prescribed.",
                "warning": "Complete the full prescribed course even if symptoms improve early."
            },
            "cetirizine": {
                "use": "Antihistamine for allergies, sneezing, and runny nose.",
                "standard_adult_dose": "10 mg once daily.",
                "warning": "May cause mild drowsiness; exercise caution while driving."
            }
        }

    def preprocess_label_image(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Denoise and apply adaptive thresholding to sharpen printed text on curved bottles
        denoised = cv2.bilateralFilter(gray, 9, 75, 75)
        thresh = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
        )
        return thresh

    def extract_text(self, image_path, fallback_text=None):
        processed_img = self.preprocess_label_image(image_path)
        if HAS_TESSERACT:
            try:
                text = pytesseract.image_to_string(processed_img)
                if text.strip():
                    return text
            except Exception:
                pass
        return fallback_text or ""

    def parse_and_advise(self, raw_text):
        text_lower = raw_text.lower()
        dosage_match = re.findall(r"\b\d+\s?(?:mg|ml|mcg)\b", text_lower)
        expiry_match = re.findall(r"(?:exp|expiry)[:\s]*([0-9]{2}/[0-9]{2,4})", text_lower)

        matched_drug = None
        for drug in self.drug_kb:
            if drug in text_lower:
                matched_drug = drug
                break

        print("\n--- Medicine Bottle Cognitive Analysis ---")
        print("Extracted OCR Text:", " | ".join(line.strip() for line in raw_text.splitlines() if line.strip()))
        print("Detected Strength :", dosage_match[0] if dosage_match else "Not detected")
        print("Detected Expiry   :", expiry_match[0] if expiry_match else "Check bottle stamp")

        if matched_drug:
            info = self.drug_kb[matched_drug]
            print(f"Identified Drug   : {matched_drug.capitalize()}")
            print(f"Primary Use       : {info['use']}")
            print(f"Dosage Guidance   : {info['standard_adult_dose']}")
            print(f"Safety Warning    : {info['warning']}")
        else:
            print("Identified Drug   : Unknown / Not in local database. Consult a pharmacist.")


def create_sample_medicine_label(filename="sample_medicine_label.png"):
    img = Image.new("RGB", (520, 220), color=(245, 248, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 510, 210], outline=(30, 80, 140), width=3)
    label_lines = [
        "MEDCARE PHARMACEUTICALS",
        "PARACETAMOL TABLETS IP 500 mg",
        "Dosage: 1 tablet every 6 hours as directed",
        "EXP: 11/2027   BATCH: B4092",
        "Keep out of reach of children."
    ]
    y = 25
    for line in label_lines:
        draw.text((25, y), line, fill=(15, 25, 35))
        y += 35
    img.save(filename)
    return filename


# ==============================================================================
# PART 2: Emotion-Aware Cognitive Assistant using Facial Expression Detection
# ==============================================================================
class EmotionCognitiveAssistant:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.smile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_smile.xml"
        )
        self.response_strategies = {
            "happy": "You seem in great spirits! Let's tackle challenging tasks or brainstorm new ideas.",
            "sad": "I notice you might be feeling down. Would you like a lighter workload, calming music, or a short break?",
            "angry": "You appear frustrated or stressed. Let's pause for a deep breath and break the problem into smaller steps.",
            "fear": "It looks like something is causing concern. I can walk you through this step-by-step at a comfortable pace.",
            "surprise": "Unexpected result? Let's review the details together so everything is clear.",
            "neutral": "You look focused and calm. Ready whenever you want to proceed!"
        }

    def detect_emotion(self, image_path):
        # Use DeepFace if installed; otherwise use OpenCV Haar feature heuristic
        if HAS_DEEPFACE:
            try:
                analysis = DeepFace.analyze(img_path=image_path, actions=["emotion"], enforce_detection=False)
                dominant = analysis[0]["dominant_emotion"].lower()
                return dominant
            except Exception:
                pass

        img = cv2.imread(image_path)
        if img is None:
            return "neutral"
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

        for (x, y, w, h) in faces:
            roi_gray = gray[y : y + h, x : x + w]
            smiles = self.smile_cascade.detectMultiScale(roi_gray, scaleFactor=1.7, minNeighbors=15)
            if len(smiles) > 0:
                return "happy"
        return "neutral"

    def interact(self, image_path, user_message=""):
        emotion = self.detect_emotion(image_path)
        reply = self.response_strategies.get(emotion, self.response_strategies["neutral"])
        print("\n--- Emotion-Aware Cognitive Assistant ---")
        if user_message:
            print(f"User Input        : {user_message}")
        print(f"Detected Emotion  : {emotion.capitalize()}")
        print(f"Adaptive Response : {reply}")


def create_sample_face_image(filename="sample_face.png"):
    img = Image.new("RGB", (300, 300), color=(235, 240, 245))
    draw = ImageDraw.Draw(img)
    # Draw simple face geometry for offline demonstration
    draw.ellipse([60, 50, 240, 230], fill=(255, 224, 189), outline=(90, 70, 50), width=3)
    draw.ellipse([105, 105, 125, 125], fill=(30, 30, 30))
    draw.ellipse([175, 105, 195, 125], fill=(30, 30, 30))
    draw.arc([110, 140, 190, 195], start=15, end=165, fill=(180, 50, 50), width=4)
    img.save(filename)
    return filename


if __name__ == "__main__":
    # 1. Run Medicine Bottle Label Reader Assistant
    label_img = create_sample_medicine_label()
    sample_ocr_fallback = "MEDCARE PHARMACEUTICALS\nPARACETAMOL TABLETS IP 500 mg\nDosage: 1 tablet every 6 hours\nEXP: 11/2027"
    med_assistant = MedicineLabelAssistant()
    extracted = med_assistant.extract_text(label_img, fallback_text=sample_ocr_fallback)
    med_assistant.parse_and_advise(extracted)

    # 2. Run Emotion-Aware Cognitive Assistant
    face_img = create_sample_face_image()
    emotion_assistant = EmotionCognitiveAssistant()
    emotion_assistant.interact(face_img, user_message="Can you help me review my assignment?")
