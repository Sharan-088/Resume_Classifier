# modelTrainer.py
# This module trains three ML models on TF-IDF resume features,
# compares their performance, and saves the best model.

import pandas as pd
import numpy as np
import joblib                          # for saving models to disk
import sys
import os

# Scikit-learn imports
from sklearn.model_selection import train_test_split  # splits data into train/test
from sklearn.linear_model import LogisticRegression   # Model 1
from sklearn.svm import LinearSVC                     # Model 2 (faster version of SVM)
from sklearn.ensemble import RandomForestClassifier   # Model 3
from sklearn.metrics import accuracy_score            # measures model accuracy

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.featureExtractor import extract_features

def load_preprocessed_data():
    """
    Loads the preprocessed resume dataset.

    Returns:
        pd.DataFrame: preprocessed resumes with cleaned_text and category
    """
    file_path = os.path.join(config.DATASET_PROCESSED_DIR, "preprocessed_resumes.csv")

    if not os.path.exists(file_path):
        print("Error: preprocessed_resumes.csv not found.")
        print("Please run datasetBuilder.py first.")
        return None

    df = pd.read_csv(file_path)
    print(f"Loaded {len(df)} preprocessed resumes")
    return df

def split_data(X, y):
    """
    Splits features and labels into training and testing sets.

    80% of data → training (model learns from this)
    20% of data → testing  (we evaluate model on this)

    Args:
        X: TF-IDF feature matrix
        y: category labels

    Returns:
        X_train, X_test, y_train, y_test
    """

    # Convert y to numpy array first to avoid pandas Arrow format issue
    import numpy as np
    y = np.array(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y
    )


    print(f"\nData split:")
    print(f"  Training set : {X_train.shape[0]} resumes (80%)")
    print(f"  Testing set  : {X_test.shape[0]} resumes (20%)")

    return X_train, X_test, y_train, y_test

def train_all_models(X_train, X_test, y_train, y_test):
    """
    Trains three ML models and compares their accuracy.

    Args:
        X_train: training features
        X_test:  testing features
        y_train: training labels
        y_test:  testing labels

    Returns:
        dict: model name → (trained model, accuracy score)
    """

    # Define the three models we want to train
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,              # maximum iterations to converge
            random_state=config.RANDOM_STATE
        ),
        "SVM (LinearSVC)": LinearSVC(
            max_iter=2000,              # SVM needs more iterations
            random_state=config.RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,           # build 100 decision trees
            random_state=config.RANDOM_STATE,
            n_jobs=-1                   # use all CPU cores for speed
        )
    }

    results = {}  # store results for each model

    print("\n" + "=" * 50)
    print("TRAINING MODELS")
    print("=" * 50)

    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")

        # Train the model on training data
        # fit() = teach the model using examples
        model.fit(X_train, y_train)

        # Test the model on unseen testing data
        # predict() = model makes predictions on new data
        y_pred = model.predict(X_test)

        # Calculate accuracy
        # accuracy = correct predictions / total predictions
        accuracy = accuracy_score(y_test, y_pred)

        results[model_name] = (model, accuracy)
        print(f"  Accuracy: {accuracy * 100:.2f}%")

    return results

def save_best_model(results):
    """
    Finds the best model by accuracy and saves it to disk.

    Args:
        results (dict): model name → (trained model, accuracy)

    Returns:
        str: name of the best model
    """

    print("\n" + "=" * 50)
    print("MODEL COMPARISON")
    print("=" * 50)

    best_model_name = None
    best_accuracy = 0
    best_model = None

    # Find the model with highest accuracy
    for model_name, (model, accuracy) in results.items():
        print(f"{model_name:25s} → {accuracy * 100:.2f}%")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model_name = model_name
            best_model = model

    print(f"\nBest Model: {best_model_name} ({best_accuracy * 100:.2f}%)")

    # Save the best model to disk
    joblib.dump(best_model, config.MODEL_PATH)
    print(f"Best model saved to: {config.MODEL_PATH}")

    # Save model name for reference
    model_info_path = os.path.join(config.MODELS_DIR, "best_model_info.txt")
    with open(model_info_path, "w") as f:
        f.write(f"Best Model: {best_model_name}\n")
        f.write(f"Accuracy: {best_accuracy * 100:.2f}%\n")

    return best_model_name

# ═════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    print("RESUME CLASSIFIER - MODEL TRAINING")
    print("=" * 50)

    # Step 1: Load preprocessed data
    df = load_preprocessed_data()
    if df is None:
        exit()

    # Step 2: Extract TF-IDF features
    X, y, vectorizer = extract_features(df)

    # Step 3: Split into train and test sets
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Step 4: Train all models and compare
    results = train_all_models(X_train, X_test, y_train, y_test)

    # Step 5: Save the best model
    best = save_best_model(results)

    print(f"\nTraining complete! '{best}' selected as best model.")
    print("Next step: Model evaluation.")
