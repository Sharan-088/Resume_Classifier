# featureExtractor.py
# This module converts cleaned resume text into numerical
# features using TF-IDF (Term Frequency - Inverse Document Frequency).
# These numbers are what the ML model actually trains on.

import pandas as pd                              # for loading CSV data
from sklearn.feature_extraction.text import TfidfVectorizer  # TF-IDF tool
import joblib                                    # for saving/loading the vectorizer
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def build_tfidf_vectorizer():
    """
    Creates and returns a TF-IDF vectorizer with our project settings.

    Settings from config.py:
    - max_features=5000  : only keep top 5000 words
    - ngram_range=(1,2)  : use single words AND two-word phrases

    Returns:
        TfidfVectorizer: configured but not yet trained vectorizer
    """

    vectorizer = TfidfVectorizer(
        # Only keep the top 5000 most important words
        # More features = slower training, fewer = less accurate
        max_features=config.TFIDF_MAX_FEATURES,

        # Use both single words (unigrams) and two-word phrases (bigrams)
        # Example unigram: "python"
        # Example bigram:  "machine learning", "software engineer"
        ngram_range=config.TFIDF_NGRAM_RANGE,

        # Ignore words that appear in more than 95% of resumes
        # These words are too common to be useful
        max_df=0.95,

        # Ignore words that appear in fewer than 2 resumes
        # These words are too rare to be useful
        min_df=2,

        # Already preprocessed, so no need for extra processing
        lowercase=False
    )

    return vectorizer

def extract_features(df):
    """
    Converts cleaned resume text into TF-IDF numerical features.

    Steps:
    1. Load preprocessed resumes
    2. Create TF-IDF vectorizer
    3. Fit vectorizer on all resume text (learns the vocabulary)
    4. Transform text into numbers
    5. Save the vectorizer for later use

    Args:
        df (pd.DataFrame): DataFrame with cleaned_text and category columns

    Returns:
        X: TF-IDF feature matrix (numbers)
        y: Category labels
        vectorizer: trained TF-IDF vectorizer
    """

    print("Building TF-IDF features...")

    # X = input features (what we train on) - the resume text
    X_text = df['cleaned_text'].values

    # y = output labels (what we predict) - the category
    import numpy as np
    import numpy as np
    y = np.array(df['category'].values)

    # Create the vectorizer
    vectorizer = build_tfidf_vectorizer()

    # fit_transform does two things:
    # 1. FIT:      learns the vocabulary from all 701 resumes
    # 2. TRANSFORM: converts each resume into a row of numbers
    # Result: a matrix of shape (701 resumes x 5000 features)
    X = vectorizer.fit_transform(X_text)

    print(f"Feature matrix shape: {X.shape}")
    print(f"  → {X.shape[0]} resumes")
    print(f"  → {X.shape[1]} features (words/phrases)")

    # Save the vectorizer to disk using joblib
    # We MUST save it because when classifying a new resume later,
    # we need the EXACT same vocabulary the model was trained on
    vectorizer_path = config.VECTORIZER_PATH
    joblib.dump(vectorizer, vectorizer_path)
    print(f"\nVectorizer saved to: {vectorizer_path}")

    return X, y, vectorizer

def show_top_words_per_category(vectorizer, df, n=10):
    """
    Shows the top TF-IDF words for each category.
    Helps us understand what words define each category.

    Args:
        vectorizer: trained TF-IDF vectorizer
        df: preprocessed DataFrame
        n: number of top words to show per category
    """

    print(f"\nTop {n} words per category:")
    print("=" * 50)

    # Get the feature names (vocabulary words)
    feature_names = vectorizer.get_feature_names_out()

    for category in config.CATEGORIES:
        # Get all resumes for this category
        category_resumes = df[df['category'] == category]['cleaned_text']

        # Combine all resumes in this category into one text
        combined_text = " ".join(category_resumes.values)

        # Transform this combined text into TF-IDF scores
        tfidf_scores = vectorizer.transform([combined_text])

        # Get indices of top n words (sorted by score)
        top_indices = tfidf_scores.toarray()[0].argsort()[-n:][::-1]

        # Get the actual words
        top_words = [feature_names[i] for i in top_indices]

        print(f"\n{category}:")
        print(f"  {', '.join(top_words)}")

# ═════════════════════════════════════════════════════════════════
# MAIN - runs when you execute this file directly
# ═════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    print("FEATURE EXTRACTION - TF-IDF")
    print("=" * 50)

    # Load preprocessed dataset
    file_path = os.path.join(config.DATASET_PROCESSED_DIR, "preprocessed_resumes.csv")

    if not os.path.exists(file_path):
        print("Error: preprocessed_resumes.csv not found.")
        print("Please run datasetBuilder.py first.")
        exit()

    df = pd.read_csv(file_path)
    print(f"Loaded {len(df)} preprocessed resumes")

    # Extract TF-IDF features
    X, y, vectorizer = extract_features(df)

    # Show top words per category
    show_top_words_per_category(vectorizer, df, n=10)

    print("\nFeature extraction complete!")
    print("Next step: Train ML models.")
