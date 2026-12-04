import os

# ─────────────────────────────────────────────
# BASE DIRECTORY
# ─────────────────────────────────────────────
# This is the root folder of the entire project.
# os.path.dirname(__file__) gives the folder where config.py lives.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ─────────────────────────────────────────────
# DATASET PATHS
# ─────────────────────────────────────────────
DATASET_RAW_DIR      = os.path.join(BASE_DIR, "dataset", "raw")
DATASET_PROCESSED_DIR = os.path.join(BASE_DIR, "dataset", "processed")

# ─────────────────────────────────────────────
# MODEL PATHS
# ─────────────────────────────────────────────
MODELS_DIR           = os.path.join(BASE_DIR, "models")
MODEL_PATH           = os.path.join(MODELS_DIR, "resume_classifier.pkl")
VECTORIZER_PATH      = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")

# ─────────────────────────────────────────────
# STORAGE PATHS (classified resumes go here)
# ─────────────────────────────────────────────
STORAGE_DIR          = os.path.join(BASE_DIR, "storage")

# ─────────────────────────────────────────────
# LOGS AND REPORTS
# ─────────────────────────────────────────────
LOGS_DIR             = os.path.join(BASE_DIR, "logs")
REPORTS_DIR          = os.path.join(BASE_DIR, "reports")

# ─────────────────────────────────────────────
# RESUME CATEGORIES
# ─────────────────────────────────────────────
# Maps our clean category names to dataset category names
CATEGORIES = [
    "ENGINEERING",
    "FINANCE",
    "BUSINESS-DEVELOPMENT",
    "HR",
    "INFORMATION-TECHNOLOGY",
    "SALES"
]

# User-friendly category names for display
CATEGORY_DISPLAY_NAMES = {
    "ENGINEERING": "Engineering",
    "FINANCE": "Finance",
    "BUSINESS-DEVELOPMENT": "Business Development",
    "HR": "Human Resources",
    "INFORMATION-TECHNOLOGY": "Information Technology",
    "SALES": "Sales"
}

# ─────────────────────────────────────────────
# TF-IDF SETTINGS
# ─────────────────────────────────────────────
TFIDF_MAX_FEATURES = 5000   # maximum number of words to consider
TFIDF_NGRAM_RANGE  = (1, 2) # use single words and two-word combinations

# ─────────────────────────────────────────────
# MODEL TRAINING SETTINGS
# ─────────────────────────────────────────────
TEST_SIZE            = 0.2   # 20% of data used for testing
RANDOM_STATE         = 42    # ensures results are reproducible
