# textPreprocessor.py
# This module cleans and preprocesses raw resume text
# before it is passed to the ML model for classification.

import re                          # 're' is Python's regex library for pattern matching
import string                      # 'string' provides a list of all punctuation characters
import nltk                        # Natural Language Toolkit
import spacy                       # Advanced NLP library for lemmatization
from nltk.corpus import stopwords  # NLTK's built-in list of common English stop words

# ─────────────────────────────────────────────
# LOAD REQUIRED NLP TOOLS
# ─────────────────────────────────────────────

# Load spaCy's English language model
# This model understands English grammar and word forms
# 'disable' speeds it up by turning off parts we don't need
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

# Load NLTK stop words for English
# stop_words is a SET of common words like "the", "is", "at", "on"
# We use a set (not list) because checking membership in a set is faster
STOP_WORDS = set(stopwords.words("english"))

def clean_text(text):
    """
    Cleans raw resume text through multiple preprocessing steps.

    Steps:
    1. Lowercase all text
    2. Remove URLs (website links)
    3. Remove email addresses
    4. Remove special characters and punctuation
    5. Remove extra whitespace

    Args:
        text (str): Raw resume text

    Returns:
        str: Cleaned text
    """

    # ─────────────────────────────────────────────
    # STEP 1: Convert all text to lowercase
    # ─────────────────────────────────────────────
    # "Python" and "python" should be treated as the same word
    text = text.lower()

    # ─────────────────────────────────────────────
    # STEP 2: Remove URLs
    # ─────────────────────────────────────────────
    # Regex pattern matches any http/https web address
    # r"http\S+" means: 'http' followed by any non-whitespace characters
    text = re.sub(r"http\S+", " ", text)

    # ─────────────────────────────────────────────
    # STEP 3: Remove email addresses
    # ─────────────────────────────────────────────
    # Regex pattern matches email format: word@word.word
    text = re.sub(r"\S+@\S+", " ", text)

    # ─────────────────────────────────────────────
    # STEP 4: Remove special characters and punctuation
    # ─────────────────────────────────────────────
    # Keep only letters (a-z) and spaces
    # Replace everything else with a space
    text = re.sub(r"[^a-z\s]", " ", text)

    # ─────────────────────────────────────────────
    # STEP 5: Remove extra whitespace
    # ─────────────────────────────────────────────
    # \s+ matches one or more whitespace characters
    # Replace them all with a single space
    text = re.sub(r"\s+", " ", text).strip()

    return text

def remove_stopwords(text):
    """
    Removes common English stop words from text.

    Example:
        Input:  "he is a software engineer at the company"
        Output: "software engineer company"

    Args:
        text (str): Cleaned text

    Returns:
        str: Text with stop words removed
    """

    # Split text into individual words (tokens)
    words = text.split()

    # Keep a word only if it is NOT in the stop words list
    # This is called list comprehension - a short way to filter a list
    filtered_words = [word for word in words if word not in STOP_WORDS]

    # Join the filtered words back into a single string
    return " ".join(filtered_words)

def lemmatize_text(text):
    """
    Reduces words to their base/root form using spaCy.

    Example:
        "running engineers managed skills"
        → "run engineer manage skill"

    Args:
        text (str): Text after stop word removal

    Returns:
        str: Lemmatized text
    """

    # Pass the text through spaCy's NLP pipeline
    # This creates a 'doc' object where each word is analyzed
    doc = nlp(text)

    # For each word (token) in the doc, get its lemma (base form)
    # Also skip very short words (length <= 2) as they add no value
    lemmatized_words = [
        token.lemma_          # the base form of the word
        for token in doc      # for every word in the document
        if len(token.text) > 2  # skip words shorter than 3 characters
    ]

    return " ".join(lemmatized_words)

def preprocess(text):
    """
    Full preprocessing pipeline.
    Combines all steps: clean → remove stopwords → lemmatize

    This is the main function other modules will call.

    Args:
        text (str): Raw resume text

    Returns:
        str: Fully preprocessed text ready for TF-IDF
    """

    # Return empty string if no text provided
    if not text or text.strip() == "":
        return ""

    # Step 1: Clean the text
    text = clean_text(text)

    # Step 2: Remove stop words
    text = remove_stopwords(text)

    # Step 3: Lemmatize
    text = lemmatize_text(text)

    return text

# ═════════════════════════════════════════════════════════════════
# TEST CODE - runs ONLY when you run this file directly
# ═════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    # Sample raw resume text for testing
    sample_text = """
    Experienced Software Engineer with 5+ years of experience!!
    Working at Google Inc. on Python, Java & C++ projects.
    Email: john@example.com | Website: https://john.com
    THE team leader who managed 10 engineers and developed
    scalable applications. Skills include running tests,
    managing databases and building REST APIs.
    """

    print("TEXT PREPROCESSING TEST")
    print("=" * 50)
    print("ORIGINAL TEXT:")
    print(sample_text)

    print("\nAFTER CLEANING:")
    cleaned = clean_text(sample_text)
    print(cleaned)

    print("\nAFTER REMOVING STOP WORDS:")
    no_stopwords = remove_stopwords(cleaned)
    print(no_stopwords)

    print("\nAFTER LEMMATIZATION (FINAL):")
    final = lemmatize_text(no_stopwords)
    print(final)

    print("\n" + "=" * 50)
    print("FULL PIPELINE RESULT:")
    result = preprocess(sample_text)
    print(result)
