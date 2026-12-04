# Resume Classifier

A machine learning application that automatically classifies resumes into predefined categories using NLP and a Tkinter GUI.

**Model Accuracy:** 92.20% (Random Forest)

---

## Categories

- Engineering
- Finance
- Business Development
- Human Resources
- Information Technology
- Sales

---

## Project Structure

```
Resume Classifier/
    dataset/
        raw/          → Original PDF resumes for training
        processed/    → Cleaned and preprocessed text data
    models/           → Saved trained ML models
    notebooks/        → Jupyter notebooks for experimentation
    src/              → Core Python scripts
    gui/              → Tkinter GUI code
    storage/          → Classified resumes saved by category
    tests/            → Test scripts
    reports/          → Model evaluation reports
    logs/             → Application logs
    config.py         → Project-wide settings
    requirements.txt  → Required libraries
    train.py          → Script to train the ML model
    app.py            → Main application entry point
    README.md         → Project documentation
```

---

## Setup Instructions

### 1. Clone the repository
```bash
git clone <repository-url>
cd "Resume Classifier"
```

### 2. Create and activate virtual environment
```bash
py -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install required libraries
```bash
pip install -r requirements.txt
```

### 4. Download NLP models
```bash
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('wordnet')"
```

---

## How to Train the Model

```bash
python train.py
```

---

## How to Run the Application

```bash
python gui\appln.py
```

The GUI window will open. Click "Upload Resume PDF" to classify a resume.

---

## Usage

### Training the Model

If you want to retrain the model from scratch:

```bash
python train.py
```

This runs the complete pipeline:
1. Filters dataset to 6 categories (701 resumes)
2. Preprocesses all resume text
3. Extracts TF-IDF features
4. Trains 3 ML models (Logistic Regression, SVM, Random Forest)
5. Saves the best model
6. Generates evaluation report

**Training time:** ~2-3 minutes

---

### Using the GUI

1. Run the application:
   ```bash
   python gui\appln.py
   ```

2. Click **"Upload Resume PDF"** and select a PDF resume

3. The app automatically:
   - Extracts text from the PDF
   - Preprocesses the text
   - Classifies the resume
   - Shows the predicted category and confidence score

4. Click **"Save to Category Folder"** to save the resume to `storage\<Category>\`

5. Click any **category folder button** to open it in Windows Explorer

---

## Project Features

✅ **PDF Text Extraction** — Extracts text from PDF resumes using PyMuPDF  
✅ **NLP Preprocessing** — Cleans text, removes stop words, applies lemmatization  
✅ **TF-IDF Vectorization** — Converts text to numerical features (5000 features)  
✅ **Multiple ML Models** — Compares Logistic Regression, SVM, Random Forest  
✅ **92.20% Accuracy** — High-performance classification  
✅ **User-Friendly GUI** — Simple Tkinter interface  
✅ **Automatic File Management** — Handles duplicates, validates files  
✅ **Logging** — All operations logged to `logs\resume_classifier.log`  

---

## Model Performance

| Model | Accuracy |
|---|---|
| Random Forest | **92.20%** ✅ |
| Logistic Regression | 90.78% |
| SVM (LinearSVC) | 90.78% |

**Detailed metrics in:** `reports\evaluation_report.txt`  
**Confusion matrix:** `reports\confusion_matrix.png`

---

## Technologies Used

| Technology     | Purpose                        |
|----------------|-------------------------------|
| Python 3.11    | Core programming language      |
| pandas, numpy  | Data handling                  |
| scikit-learn   | ML models + TF-IDF             |
| nltk, spaCy    | Natural Language Processing    |
| PyMuPDF        | PDF text extraction            |
| joblib         | Saving and loading models      |
| matplotlib     | Visualization                  |
| Tkinter        | Graphical User Interface       |

---

## Author

Sharan Raja
