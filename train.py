# train.py
# Complete training pipeline for the Resume Classifier.
# This script runs all training steps from start to finish:
# 1. Prepare dataset
# 2. Build processed dataset
# 3. Extract TF-IDF features
# 4. Train models
# 5. Evaluate the best model

import sys
import os

# Import our training modules
from src import prepareDataset
from src import datasetBuilder
from src import Trainer
from src import Evaluator

def main():
    """
    Runs the complete training pipeline.
    """

    print("=" * 60)
    print("RESUME CLASSIFIER - COMPLETE TRAINING PIPELINE")
    print("=" * 60)

    # ─────────────────────────────────────────────
    # STEP 1: Filter dataset to our 6 categories
    # ─────────────────────────────────────────────
    print("\n[1/4] Filtering dataset to 6 categories...")
    print("-" * 60)

    # We call the main code from prepareDataset module
    # This filters the raw CSV to only our 6 categories
    import pandas as pd
    import config

    df = pd.read_csv(os.path.join(config.DATASET_RAW_DIR, "Resume.csv"))
    df_filtered = df[df['Category'].isin(config.CATEGORIES)]
    df_filtered = df_filtered[['Resume_str', 'Category']].copy()
    df_filtered.columns = ['resume_text', 'category']
    df_filtered = df_filtered.dropna(subset=['resume_text'])
    df_filtered.to_csv(
        os.path.join(config.DATASET_PROCESSED_DIR, "filtered_resumes.csv"),
        index=False
    )
    print(f"✓ Filtered dataset saved: {len(df_filtered)} resumes")

    # ─────────────────────────────────────────────
    # STEP 2: Preprocess all resumes
    # ─────────────────────────────────────────────
    print("\n[2/4] Preprocessing all resumes (this takes 1-2 minutes)...")
    print("-" * 60)

    # Load filtered dataset
    df = pd.read_csv(os.path.join(config.DATASET_PROCESSED_DIR, "filtered_resumes.csv"))

    # Apply preprocessing
    from src.textProcessor import preprocess
    from tqdm import tqdm
    tqdm.pandas(desc="Processing")
    df['cleaned_text'] = df['resume_text'].progress_apply(preprocess)
    df = df[df['cleaned_text'].str.strip() != ""]

    # Save preprocessed dataset
    final_df = df[['cleaned_text', 'category']].copy()
    final_df.to_csv(
        os.path.join(config.DATASET_PROCESSED_DIR, "preprocessed_resumes.csv"),
        index=False
    )
    print(f"✓ Preprocessed dataset saved: {len(final_df)} resumes")

    # ─────────────────────────────────────────────
    # STEP 3: Train models
    # ─────────────────────────────────────────────
    print("\n[3/4] Training machine learning models...")
    print("-" * 60)

    # Load preprocessed data
    from src.featureExtractor import extract_features
    import numpy as np
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(os.path.join(config.DATASET_PROCESSED_DIR, "preprocessed_resumes.csv"))
    X, y, vectorizer = extract_features(df)
    y = np.array(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y
    )

    # Train models
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    import joblib

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE),
        "SVM (LinearSVC)": LinearSVC(max_iter=2000, random_state=config.RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE, n_jobs=-1)
    }

    results = {}
    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        results[model_name] = (model, accuracy)
        print(f"  Accuracy: {accuracy * 100:.2f}%")

    # Save best model
    best_model_name = max(results, key=lambda k: results[k][1])
    best_model = results[best_model_name][0]
    best_accuracy = results[best_model_name][1]

    joblib.dump(best_model, config.MODEL_PATH)
    print(f"\n✓ Best model saved: {best_model_name} ({best_accuracy * 100:.2f}%)")

    # ─────────────────────────────────────────────
    # STEP 4: Evaluate model
    # ─────────────────────────────────────────────
    print("\n[4/4] Evaluating model...")
    print("-" * 60)

    from sklearn.metrics import classification_report
    y_pred = best_model.predict(X_test)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=config.CATEGORIES))

    # Save evaluation report
    report = classification_report(y_test, y_pred, target_names=config.CATEGORIES)
    report_path = os.path.join(config.REPORTS_DIR, "evaluation_report.txt")
    with open(report_path, "w") as f:
        f.write("RESUME CLASSIFIER - EVALUATION REPORT\n")
        f.write("=" * 60 + "\n")
        f.write(f"Best Model: {best_model_name}\n")
        f.write(f"Overall Accuracy: {best_accuracy * 100:.2f}%\n\n")
        f.write("Classification Report:\n")
        f.write("-" * 60 + "\n")
        f.write(report)

    print(f"\n✓ Evaluation report saved to: {report_path}")

    # ─────────────────────────────────────────────
    # DONE
    # ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"Model        : {best_model_name}")
    print(f"Accuracy     : {best_accuracy * 100:.2f}%")
    print(f"Model saved  : {config.MODEL_PATH}")
    print(f"Vectorizer   : {config.VECTORIZER_PATH}")
    print("\nYou can now run the GUI: python gui\\appln.py")

if __name__ == "__main__":
    main()
