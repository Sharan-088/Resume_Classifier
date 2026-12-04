# Evaluator.py
# This module evaluates the trained ML model in detail.
# It goes beyond simple accuracy to show precision, recall,
# F1-score, and a confusion matrix for each category.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import sys
import os

# Scikit-learn evaluation tools
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,           # overall correct predictions percentage
    precision_score,          # how precise the model is per category
    recall_score,             # how many actual cases the model caught
    f1_score,                 # balance between precision and recall
    classification_report,    # full report with all metrics per category
    confusion_matrix          # table of predicted vs actual categories
)

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.featureExtractor import extract_features

def load_model_and_data():
    """
    Loads the saved best model and preprocessed dataset.

    Returns:
        model: trained ML model
        X_test: test features
        y_test: true test labels
    """

    # Load the saved best model
    if not os.path.exists(config.MODEL_PATH):
        print("Error: No trained model found.")
        print("Please run Trainer.py first.")
        return None, None, None

    model = joblib.load(config.MODEL_PATH)
    print(f"Loaded model from: {config.MODEL_PATH}")

    # Load preprocessed data
    file_path = os.path.join(config.DATASET_PROCESSED_DIR, "preprocessed_resumes.csv")
    df = pd.read_csv(file_path)

    # Recreate the same train/test split used during training
    # Using the same random_state ensures we get the exact same split
    X, y, vectorizer = extract_features(df)
    y = np.array(y)

    _, X_test, _, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y
    )

    print(f"Test set: {X_test.shape[0]} resumes")
    return model, X_test, y_test

def print_evaluation_report(model, X_test, y_test):
    """
    Prints a detailed classification report showing:
    - Accuracy
    - Precision per category
    - Recall per category
    - F1-score per category

    Args:
        model: trained ML model
        X_test: test features
        y_test: true labels
    """

    # Get model predictions on test data
    y_pred = model.predict(X_test)

    # Overall accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print("\n" + "=" * 60)
    print("MODEL EVALUATION REPORT")
    print("=" * 60)
    print(f"Overall Accuracy: {accuracy * 100:.2f}%")

    # Full classification report
    # Shows precision, recall, f1-score for each category
    print("\nDetailed Classification Report:")
    print("-" * 60)
    print(classification_report(y_test, y_pred, target_names=config.CATEGORIES))

    return y_pred

def plot_confusion_matrix(y_test, y_pred):
    """
    Creates and saves a visual confusion matrix.

    The confusion matrix shows:
    - Rows = Actual categories
    - Columns = Predicted categories
    - Diagonal = Correct predictions (we want these high)
    - Off-diagonal = Wrong predictions (we want these low)

    Args:
        y_test: true labels
        y_pred: predicted labels
    """

    # Create confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=config.CATEGORIES)

    # Create a short display name for each category
    short_names = ["ENG", "FIN", "BIZ-DEV", "HR", "IT", "SALES"]

    # Create the plot
    plt.figure(figsize=(10, 8))

    # sns.heatmap draws the colored grid
    # annot=True shows the numbers inside each cell
    # fmt='d' formats numbers as integers
    sns.heatmap(
        cm,
        annot=True,          # show numbers in cells
        fmt='d',             # integer format
        cmap='Blues',        # blue color scheme
        xticklabels=short_names,
        yticklabels=short_names
    )

    plt.title('Confusion Matrix - Resume Classifier', fontsize=14)
    plt.ylabel('Actual Category')
    plt.xlabel('Predicted Category')
    plt.tight_layout()

    # Save the plot to reports folder
    report_path = os.path.join(config.REPORTS_DIR, "confusion_matrix.png")
    plt.savefig(report_path)
    print(f"\nConfusion matrix saved to: {report_path}")

    # Show the plot
    plt.show()

def save_evaluation_report(model, X_test, y_test, y_pred):
    """
    Saves the evaluation report as a text file.

    Args:
        model: trained ML model
        X_test: test features
        y_test: true labels
        y_pred: predicted labels
    """

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=config.CATEGORIES)

    report_path = os.path.join(config.REPORTS_DIR, "evaluation_report.txt")

    with open(report_path, "w") as f:
        f.write("RESUME CLASSIFIER - EVALUATION REPORT\n")
        f.write("=" * 60 + "\n")
        f.write(f"Overall Accuracy: {accuracy * 100:.2f}%\n\n")
        f.write("Classification Report:\n")
        f.write("-" * 60 + "\n")
        f.write(report)

    print(f"Evaluation report saved to: {report_path}")

# ═════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    print("RESUME CLASSIFIER - MODEL EVALUATION")
    print("=" * 60)

    # Step 1: Load model and test data
    model, X_test, y_test = load_model_and_data()
    if model is None:
        exit()

    # Step 2: Print detailed evaluation report
    y_pred = print_evaluation_report(model, X_test, y_test)

    # Step 3: Plot and save confusion matrix
    plot_confusion_matrix(y_test, y_pred)

    # Step 4: Save report to file
    save_evaluation_report(model, X_test, y_test, y_pred)

    print("\nEvaluation complete!")
