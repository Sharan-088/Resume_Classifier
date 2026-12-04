# pdf_extractor.py
# This module extracts text from PDF resume files using PyMuPDF (fitz)

import pymupdf as fitz  # PyMuPDF library - used to read PDF files
import os    # Used to check if files exist and get file info

def extract_text_from_pdf(pdf_path):
    """
    Extracts and returns all text from a PDF file.

    How it works:
    1. Opens the PDF file
    2. Loops through every page
    3. Extracts text from each page
    4. Combines all page text into one string
    5. Returns the complete text

    Args:
        pdf_path (str): Full path to the PDF file (e.g., "C:\\resumes\\john_resume.pdf")

    Returns:
        str: All extracted text from the PDF, or empty string if extraction fails
    """

    # ─────────────────────────────────────────────
    # STEP 1: Check if the file actually exists
    # ─────────────────────────────────────────────
    if not os.path.exists(pdf_path):
        print(f"Error: File not found -> {pdf_path}")
        return ""

    # ─────────────────────────────────────────────
    # STEP 2: Check if the file is actually a PDF
    # ─────────────────────────────────────────────
    # We check if filename ends with .pdf (case-insensitive)
    if not pdf_path.lower().endswith(".pdf"):
        print(f"Error: File is not a PDF -> {pdf_path}")
        return ""

    # ─────────────────────────────────────────────
    # STEP 3: Create a variable to store all text
    # ─────────────────────────────────────────────
    extracted_text = ""

    try:
        # ─────────────────────────────────────────────
        # STEP 4: Open the PDF file using PyMuPDF
        # ─────────────────────────────────────────────
        # fitz.open() returns a PDF document object
        pdf_document = fitz.open(pdf_path)

        # ─────────────────────────────────────────────
        # STEP 5: Loop through every page in the PDF
        # ─────────────────────────────────────────────
        # len(pdf_document) gives us the total number of pages
        # range() creates numbers from 0 to (page_count - 1)
        for page_number in range(len(pdf_document)):

            # Get the specific page object
            page = pdf_document[page_number]

            # Extract all text from this page
            # get_text() reads visible text from the page
            page_text = page.get_text()

            # Add this page's text to our complete text
            # \n adds a newline after each page
            extracted_text += page_text + "\n"

        # ─────────────────────────────────────────────
        # STEP 6: Close the PDF file (important!)
        # ─────────────────────────────────────────────
        # Always close files after reading to free memory
        pdf_document.close()

        # ─────────────────────────────────────────────
        # STEP 7: Clean up extra whitespace
        # ─────────────────────────────────────────────
        # strip() removes leading/trailing whitespace
        extracted_text = extracted_text.strip()

        # ─────────────────────────────────────────────
        # STEP 8: Check if we actually got any text
        # ─────────────────────────────────────────────
        if extracted_text == "":
            print(f"Warning: No text found in PDF -> {pdf_path}")
            return ""

        return extracted_text

    except Exception as e:
        # If anything goes wrong, print the error and return empty string
        print(f"Error reading PDF: {e}")
        return ""

def get_pdf_info(pdf_path):
    """
    Returns basic information about a PDF file.

    Args:
        pdf_path (str): Full path to the PDF file

    Returns:
        dict: Dictionary with file name, page count, and file size
              Returns empty dict if file doesn't exist
    """

    # Check if file exists
    if not os.path.exists(pdf_path):
        return {}

    try:
        # Open the PDF
        pdf_document = fitz.open(pdf_path)

        # Create a dictionary with PDF information
        info = {
            "file_name": os.path.basename(pdf_path),    # Just the filename without full path
            "page_count": len(pdf_document),            # Number of pages
            "file_size_kb": round(os.path.getsize(pdf_path) / 1024, 2)  # File size in KB
        }

        # Close the PDF
        pdf_document.close()

        return info

    except Exception as e:
        print(f"Error getting PDF info: {e}")
        return {}

# ═════════════════════════════════════════════════════════════════
# TEST CODE - This runs ONLY when you run this file directly
# It won't run when this module is imported by other files
# ═════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("PDF Extractor - Test Mode")
    print("=" * 40)

    # Ask user to enter a PDF path for testing
    test_path = input("Enter the full path to a PDF resume for testing: ").strip()

    if test_path:
        # First, get PDF information
        info = get_pdf_info(test_path)
        if info:
            print(f"\nFile Name  : {info['file_name']}")
            print(f"Pages      : {info['page_count']}")
            print(f"File Size  : {info['file_size_kb']} KB")

        # Extract text from the PDF
        print("\nExtracting text...")
        text = extract_text_from_pdf(test_path)

        if text:
            print(f"\nExtracted {len(text)} characters")
            print("\nFirst 500 characters of extracted text:")
            print("-" * 40)
            print(text[:500])
        else:
            print("No text extracted.")
    else:
        print("No path entered. Test skipped.")
