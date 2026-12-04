# fileManager.py
# This module handles all file operations for the Resume Classifier.
# It saves classified resumes into category folders,
# handles duplicates, validates files, and logs all operations.

import os
import shutil      # for copying files
import logging     # for writing logs
import sys
from datetime import datetime   # for timestamps in logs

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ─────────────────────────────────────────────
# SETUP LOGGING
# ─────────────────────────────────────────────
# Logging saves a record of every operation to a .log file
# This helps us debug issues and track what happened

def setup_logger():
    """
    Sets up the application logger.
    Writes logs to logs/resume_classifier.log

    Log format:
    2026-12-03 14:30:00 - INFO - Resume saved: john_resume.pdf → Engineering
    """

    log_path = os.path.join(config.LOGS_DIR, "resume_classifier.log")

    # Create logs directory if it doesn't exist
    os.makedirs(config.LOGS_DIR, exist_ok=True)

    # Configure logging
    logging.basicConfig(
        filename=log_path,           # write logs to this file
        level=logging.INFO,          # log INFO and above (INFO, WARNING, ERROR)
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    return logging.getLogger(__name__)

# Create logger instance
logger = setup_logger()

# ─────────────────────────────────────────────
# FILE VALIDATION
# ─────────────────────────────────────────────

def validate_pdf(file_path):
    """
    Validates that a file is a proper PDF resume.

    Checks:
    1. File exists
    2. File has .pdf extension
    3. File size is not too small (empty PDF)
    4. File size is not too large

    Args:
        file_path (str): Full path to the file

    Returns:
        tuple: (is_valid: bool, error_message: str)
    """

    # Check 1: Does the file exist?
    if not os.path.exists(file_path):
        return False, "File does not exist."

    # Check 2: Is it a PDF?
    if not file_path.lower().endswith(".pdf"):
        return False, "File is not a PDF. Please upload a .pdf file."

    # Check 3: Is the file too small?
    # A valid PDF is at least 1KB
    file_size_kb = os.path.getsize(file_path) / 1024
    if file_size_kb < 1:
        return False, "File is too small. It may be empty or corrupted."

    # Check 4: Is the file too large?
    # We set a 10MB limit for resume PDFs
    if file_size_kb > 10240:  # 10MB in KB
        return False, "File is too large (max 10MB). Please upload a smaller file."

    return True, "Valid"

# ─────────────────────────────────────────────
# FOLDER MANAGEMENT
# ─────────────────────────────────────────────

def create_category_folders():
    """
    Creates a folder for each category inside storage/.
    Called once when the app starts.

    Creates:
    storage/
        Engineering/
        Finance/
        Business Development/
        Human Resources/
        Information Technology/
        Sales/
    """

    created = []

    for category in config.CATEGORIES:
        # Get the display name for folder
        folder_name = config.CATEGORY_DISPLAY_NAMES.get(category, category)
        folder_path = os.path.join(config.STORAGE_DIR, folder_name)

        # exist_ok=True means no error if folder already exists
        os.makedirs(folder_path, exist_ok=True)
        created.append(folder_name)

    logger.info(f"Category folders verified: {created}")
    return created

def get_category_folder_path(display_name):
    """
    Returns the full path to a category folder.

    Args:
        display_name (str): e.g. "Engineering"

    Returns:
        str: full folder path
    """
    return os.path.join(config.STORAGE_DIR, display_name)

def get_category_file_count(display_name):
    """
    Counts how many PDF files are inside a category folder.

    Args:
        display_name (str): category display name

    Returns:
        int: number of PDF files in the folder
    """
    folder_path = get_category_folder_path(display_name)

    if not os.path.exists(folder_path):
        return 0

    # Count only .pdf files
    pdf_files = [f for f in os.listdir(folder_path) if f.lower().endswith(".pdf")]
    return len(pdf_files)

# ─────────────────────────────────────────────
# FILE SAVING
# ─────────────────────────────────────────────

def save_resume_to_category(source_path, display_name):
    """
    Copies a resume PDF into its predicted category folder.

    Features:
    - Validates file before saving
    - Handles duplicate filenames automatically
    - Logs the operation
    - Preserves the original file (uses copy, not move)

    Args:
        source_path (str): full path to the original PDF
        display_name (str): predicted category display name

    Returns:
        tuple: (success: bool, message: str, saved_path: str)
    """

    # ─── Validate the file first ───
    is_valid, error_msg = validate_pdf(source_path)
    if not is_valid:
        logger.warning(f"Invalid file rejected: {source_path} - {error_msg}")
        return False, error_msg, ""

    # ─── Build destination folder path ───
    dest_folder = get_category_folder_path(display_name)
    os.makedirs(dest_folder, exist_ok=True)

    # ─── Build destination file path ───
    filename = os.path.basename(source_path)
    dest_path = os.path.join(dest_folder, filename)

    # ─── Handle duplicate filenames ───
    # If file already exists, add _1, _2, _3 etc.
    # Example: resume.pdf → resume_1.pdf → resume_2.pdf
    counter = 1
    name, ext = os.path.splitext(filename)

    while os.path.exists(dest_path):
        new_filename = f"{name}_{counter}{ext}"
        dest_path = os.path.join(dest_folder, new_filename)
        counter += 1

    # ─── Copy the file ───
    # shutil.copy2 copies file AND preserves metadata (timestamps)
    # We use copy (not move) to preserve the original
    try:
        shutil.copy2(source_path, dest_path)

        saved_filename = os.path.basename(dest_path)
        success_msg = f"Saved '{saved_filename}' to {display_name} folder."

        logger.info(
            f"Resume saved: {filename} → {display_name} "
            f"(as {saved_filename})"
        )

        return True, success_msg, dest_path

    except Exception as e:
        error_msg = f"Failed to save file: {str(e)}"
        logger.error(f"Save failed: {source_path} - {str(e)}")
        return False, error_msg, ""

def get_resumes_in_folder(display_name):
    """
    Returns a list of all PDF files in a category folder.

    Args:
        display_name (str): category display name

    Returns:
        list: list of PDF filenames (not full paths)
    """

    folder_path = get_category_folder_path(display_name)

    if not os.path.exists(folder_path):
        return []

    # Get all PDF files and sort alphabetically
    pdf_files = sorted([
        f for f in os.listdir(folder_path)
        if f.lower().endswith(".pdf")
    ])

    return pdf_files

# ═════════════════════════════════════════════════════════════════
# TEST CODE
# ═════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    print("FILE MANAGER TEST")
    print("=" * 50)

    # Test 1: Create folders
    print("\nTest 1: Creating category folders...")
    folders = create_category_folders()
    print(f"Created: {folders}")

    # Test 2: Validate a PDF
    print("\nTest 2: PDF Validation")
    test_path = input("Enter a PDF path to validate: ").strip()
    if test_path:
        valid, msg = validate_pdf(test_path)
        print(f"Valid: {valid}")
        print(f"Message: {msg}")

        # Test 3: Save to folder
        if valid:
            print("\nTest 3: Saving to Engineering folder...")
            success, message, saved_path = save_resume_to_category(
                test_path, "Engineering"
            )
            print(f"Success: {success}")
            print(f"Message: {message}")
            print(f"Saved to: {saved_path}")

    # Test 4: Count files in folders
    print("\nTest 4: File counts per category")
    for category in config.CATEGORIES:
        name = config.CATEGORY_DISPLAY_NAMES[category]
        count = get_category_file_count(name)
        print(f"  {name:25s}: {count} files")

    print("\nFile manager test complete!")

