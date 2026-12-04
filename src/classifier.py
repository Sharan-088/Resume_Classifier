# Classifier.py
# This is the core classification module.
# It takes a PDF resume, extracts and preprocesses the text,
# and uses the trained model to predict the category.

import joblib    # for loading saved model and vectorizer
import sys
import os
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.pdfExtractor import extract_text_from_pdf
from src.textProcessor import preprocess

def load_model_and_vectorizer():
    """
    Loads the saved ML model and TF-IDF vectorizer from disk.

    Both were saved during training.
    We MUST use the same vectorizer used during training
    because it contains the exact vocabulary the model learned from.

    Returns:
        model: trained ML model
        vectorizer: trained TF-IDF vectorizer
        or (None, None) if files are missing
    """

    # Check if model file exists
    if not os.path.exists(config.MODEL_PATH):
        print("Error: Model file not found.")
        print(f"Expected at: {config.MODEL_PATH}")
        print("Please run Trainer.py first.")
        return None, None

    # Check if vectorizer file exists
    if not os.path.exists(config.VECTORIZER_PATH):
        print("Error: Vectorizer file not found.")
        print(f"Expected at: {config.VECTORIZER_PATH}")
        print("Please run Trainer.py first.")
        return None, None

    # Load both files from disk
    model = joblib.load(config.MODEL_PATH)
    vectorizer = joblib.load(config.VECTORIZER_PATH)

    return model, vectorizer

def classify_resume(pdf_path):
    """
    Full pipeline: PDF → Text → Preprocess → Predict → Result

    Steps:
    1. Extract text from PDF
    2. Preprocess the text
    3. Convert to TF-IDF features
    4. Predict category
    5. Get confidence scores

    Args:
        pdf_path (str): Full path to the PDF resume file

    Returns:
        dict: {
            'category': predicted category name (display name),
            'raw_category': raw category label (e.g. 'ENGINEERING'),
            'confidence': confidence percentage (e.g. 87.5),
            'all_scores': dict of all categories with their scores,
            'extracted_text': raw extracted text,
            'error': error message if something went wrong
        }
    """

    result = {
        'category': None,
        'raw_category': None,
        'confidence': None,
        'all_scores': {},
        'extracted_text': '',
        'error': None
    }

    # ─────────────────────────────────────────────
    # STEP 1: Load model and vectorizer
    # ─────────────────────────────────────────────
    model, vectorizer = load_model_and_vectorizer()
    if model is None:
        result['error'] = "Model or vectorizer not found. Please train the model first."
        return result

    # ─────────────────────────────────────────────
    # STEP 2: Extract text from PDF
    # ─────────────────────────────────────────────
    print(f"Extracting text from: {os.path.basename(pdf_path)}")
    raw_text = extract_text_from_pdf(pdf_path)

    if not raw_text:
        result['error'] = "Could not extract text from PDF. The file may be empty or image-based."
        return result

    result['extracted_text'] = raw_text
    print(f"Extracted {len(raw_text)} characters")

    # ─────────────────────────────────────────────
    # STEP 3: Preprocess the extracted text
    # ─────────────────────────────────────────────
    print("Preprocessing text...")
    cleaned_text = preprocess(raw_text)

    if not cleaned_text:
        result['error'] = "Text preprocessing returned empty result."
        return result

    # ─────────────────────────────────────────────
    # STEP 4: Convert text to TF-IDF features
    # ─────────────────────────────────────────────
    # transform() converts our text using the SAME vocabulary
    # that was learned during training
    # We wrap in a list [] because vectorizer expects a list of texts
    features = vectorizer.transform([cleaned_text])

    # ─────────────────────────────────────────────
    # STEP 5: Predict the category
    # ─────────────────────────────────────────────
    # predict() returns the category with highest probability
    predicted_raw = model.predict(features)[0]

    # ─────────────────────────────────────────────
    # STEP 6: Get confidence scores
    # ─────────────────────────────────────────────
    # predict_proba() returns probabilities for ALL categories
    # This works for Random Forest
    if hasattr(model, 'predict_proba'):
        # Get probability scores for all categories
        probabilities = model.predict_proba(features)[0]
        classes = model.classes_

        # Build a dictionary of category → confidence score
        all_scores = {}
        for cls, prob in zip(classes, probabilities):
            display_name = config.CATEGORY_DISPLAY_NAMES.get(cls, cls)
            all_scores[display_name] = round(prob * 100, 2)

        # Get the confidence for the predicted category
        predicted_index = list(classes).index(predicted_raw)
        confidence = round(probabilities[predicted_index] * 100, 2)

    else:
        # Fallback if model doesn't support probabilities
        all_scores = {}
        confidence = None

    # ─────────────────────────────────────────────
    # STEP 7: Get the display name for the category
    # ─────────────────────────────────────────────
    display_name = config.CATEGORY_DISPLAY_NAMES.get(predicted_raw, predicted_raw)

    result['category'] = display_name
    result['raw_category'] = predicted_raw
    result['confidence'] = confidence
    result['all_scores'] = all_scores

    return result

# ═════════════════════════════════════════════════════════════════
# TEST CODE - runs when you execute this file directly
# ═════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    print("RESUME CLASSIFIER - PREDICTION TEST")
    print("=" * 50)

    # Ask user for a PDF path to test
    pdf_path = input("Enter full path to a PDF resume: ").strip()

    if not pdf_path:
        print("No path entered. Exiting.")
        exit()

    # Run classification
    result = classify_resume(pdf_path)

    # Show results
    print("\n" + "=" * 50)
    print("CLASSIFICATION RESULT")
    print("=" * 50)

    if result['error']:
        print(f"Error: {result['error']}")
    else:
        print(f"Predicted Category : {result['category']}")
        print(f"Confidence Score   : {result['confidence']}%")

        if result['all_scores']:
            print("\nAll Category Scores:")
            print("-" * 40)
            # Sort by score (highest first)
            sorted_scores = sorted(
                result['all_scores'].items(),
                key=lambda x: x[1],
                reverse=True
            )
            for category, score in sorted_scores:
                # Visual bar using █ characters
                bar = "█" * int(score / 5)
                print(f"  {category:25s} {score:6.2f}%  {bar}")
