# datasetBuilder.py
# This module loads the filtered resume dataset,
# applies full text preprocessing to every resume,
# and saves the final cleaned dataset for ML training.

import pandas as pd       # for loading and saving CSV files
import sys                # for adding project root to Python path
import os                 # for building file paths
from tqdm import tqdm     # for showing a progress bar

# ─────────────────────────────────────────────
# ADD PROJECT ROOT TO PATH
# ─────────────────────────────────────────────
# This allows us to import config.py and textProcessor.py
# from outside the src\ folder
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config                            # project settings and paths
from src.textProcessor import preprocess # our preprocessing function

# ─────────────────────────────────────────────
# STEP 1: Load the filtered dataset
# ─────────────────────────────────────────────
def load_filtered_dataset():
    """
    Loads the filtered_resumes.csv file.

    Returns:
        pd.DataFrame: DataFrame with resume_text and category columns
    """

    file_path = os.path.join(config.DATASET_PROCESSED_DIR, "filtered_resumes.csv")

    # Check if file exists
    if not os.path.exists(file_path):
        print(f"Error: filtered_resumes.csv not found at {file_path}")
        print("Please run prepareDataset.py first.")
        return None

    df = pd.read_csv(file_path)
    print(f"Loaded {len(df)} resumes from filtered_resumes.csv")
    return df

# ─────────────────────────────────────────────
# STEP 2: Apply preprocessing to all resumes
# ─────────────────────────────────────────────
def preprocess_all_resumes(df):
    """
    Applies the full preprocessing pipeline to every resume.

    Uses tqdm to show a progress bar during processing
    since 701 resumes takes some time.

    Args:
        df (pd.DataFrame): DataFrame with raw resume text

    Returns:
        pd.DataFrame: DataFrame with cleaned resume text
    """

    print("\nPreprocessing all resumes...")
    print("This may take 1-2 minutes due to spaCy lemmatization.\n")

    # tqdm wraps around df['resume_text'] to show a progress bar
    # We apply our preprocess() function to each resume text
    tqdm.pandas(desc="Processing resumes")
    df['cleaned_text'] = df['resume_text'].progress_apply(preprocess)

    # Remove any rows where preprocessing returned empty string
    before = len(df)
    df = df[df['cleaned_text'].str.strip() != ""]
    after = len(df)

    if before != after:
        print(f"\nRemoved {before - after} empty resumes after preprocessing.")

    print(f"\nPreprocessing complete! {after} resumes ready.")
    return df

# ─────────────────────────────────────────────
# STEP 3: Save the preprocessed dataset
# ─────────────────────────────────────────────
def save_preprocessed_dataset(df):
    """
    Saves the final preprocessed dataset as a CSV file.

    Saves two columns:
    - cleaned_text: preprocessed resume text
    - category: the label (ENGINEERING, FINANCE, etc.)

    Args:
        df (pd.DataFrame): Preprocessed DataFrame
    """

    # Keep only the columns we need for ML training
    final_df = df[['cleaned_text', 'category']].copy()

    # Save to processed folder
    output_path = os.path.join(config.DATASET_PROCESSED_DIR, "preprocessed_resumes.csv")
    final_df.to_csv(output_path, index=False)

    print(f"\nSaved preprocessed dataset to: {output_path}")
    print(f"Total resumes: {len(final_df)}")

    # Show final category distribution
    print("\nFinal category distribution:")
    print(final_df['category'].value_counts())

# ═════════════════════════════════════════════════════════════════
# MAIN - runs all steps in order
# ═════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    print("DATASET BUILDER")
    print("=" * 50)

    # Step 1: Load dataset
    df = load_filtered_dataset()
    if df is None:
        exit()

    # Step 2: Preprocess all resumes
    df = preprocess_all_resumes(df)

    # Step 3: Save final dataset
    save_preprocessed_dataset(df)

    print("\nDataset preparation complete!")
    print("Next step: TF-IDF feature extraction and ML training.")
