# gui/app.py
# Main GUI application for the Resume Classifier.
# Built using Tkinter - Python's built-in GUI library.
# This file connects the GUI with the classifier backend.

import tkinter as tk                      # main GUI library
from tkinter import ttk                   # themed widgets (better looking)
from tkinter import filedialog            # file browser popup
from tkinter import messagebox            # popup message boxes
import sys
import os
import subprocess                         # for opening files/folders

# Add project root to path so we can import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.classifier import classify_resume
from src import fileManager


# ─────────────────────────────────────────────
# CREATE STORAGE FOLDERS ON STARTUP
# ─────────────────────────────────────────────
def create_storage_folders():
    """
    Creates a folder inside storage/ for each category.
    These folders store classified resumes.
    Called once when the app starts.
    """
    for category in config.CATEGORIES:
        # Get the display name for the folder
        folder_name = config.CATEGORY_DISPLAY_NAMES.get(category, category)
        folder_path = os.path.join(config.STORAGE_DIR, folder_name)
        os.makedirs(folder_path, exist_ok=True)

# ─────────────────────────────────────────────
# MAIN APPLICATION CLASS
# ─────────────────────────────────────────────
class ResumeClassifierApp:
    """
    Main application class.
    All GUI elements and logic are inside this class.
    """

    def __init__(self, root):
        """
        Constructor - called when app starts.
        Sets up the entire GUI layout.

        Args:
            root: the main Tkinter window
        """

        self.root = root

        # Set window title
        self.root.title("Resume Classifier")

        # Set window size (width x height)
        self.root.geometry("700x600")

        # Prevent window from being resized
        self.root.resizable(False, False)

        # Set background color
        self.root.configure(bg="#f0f4f8")

        # Store current PDF path
        self.current_pdf_path = None

        # Build all sections of the GUI
        self.create_header()
        self.create_upload_section()
        self.create_result_section()
        self.create_folder_section()

        # Create storage folders on startup using fileManager
        fileManager.create_category_folders()


    def create_header(self):
        """
        Creates the top header bar with the app title.
        """

        # Header frame - a container for the title
        header_frame = tk.Frame(
            self.root,
            bg="#2c3e50",      # dark blue background
            pady=15
        )
        header_frame.pack(fill="x")  # stretch across full width

        # App title label
        title_label = tk.Label(
            header_frame,
            text="📄 Resume Classifier",
            font=("Helvetica", 20, "bold"),
            bg="#2c3e50",        # match frame background
            fg="white"           # white text
        )
        title_label.pack()

        # Subtitle
        subtitle_label = tk.Label(
            header_frame,
            text="Upload a PDF resume to classify it automatically",
            font=("Helvetica", 10),
            bg="#2c3e50",
            fg="#bdc3c7"         # light grey text
        )
        subtitle_label.pack()

    def create_upload_section(self):
        """
        Creates the upload button and file name display.
        """

        # Upload section frame
        upload_frame = tk.Frame(
            self.root,
            bg="#f0f4f8",
            pady=20
        )
        upload_frame.pack(fill="x", padx=30)

        # Upload button
        self.upload_btn = tk.Button(
            upload_frame,
            text="📂  Upload Resume PDF",
            font=("Helvetica", 12, "bold"),
            bg="#3498db",        # blue button
            fg="white",
            padx=20,
            pady=10,
            relief="flat",       # flat style (no 3D border)
            cursor="hand2",      # hand cursor on hover
            command=self.upload_resume   # call this function when clicked
        )
        self.upload_btn.pack()

        # Label showing selected file name
        self.file_label = tk.Label(
            upload_frame,
            text="No file selected",
            font=("Helvetica", 10),
            bg="#f0f4f8",
            fg="#7f8c8d"         # grey text
        )
        self.file_label.pack(pady=5)

    def create_result_section(self):
        """
        Creates the result display area showing:
        - Predicted category
        - Confidence score
        - Confidence progress bar
        - All category scores
        """

        # Result frame with a border
        result_frame = tk.LabelFrame(
            self.root,
            text=" Classification Result ",
            font=("Helvetica", 11, "bold"),
            bg="#f0f4f8",
            fg="#2c3e50",
            padx=20,
            pady=15
        )
        result_frame.pack(fill="x", padx=30, pady=10)

        # Predicted category row
        tk.Label(
            result_frame,
            text="Predicted Category:",
            font=("Helvetica", 11, "bold"),
            bg="#f0f4f8",
            fg="#2c3e50"
        ).grid(row=0, column=0, sticky="w", pady=5)

        # Category result value
        self.category_label = tk.Label(
            result_frame,
            text="—",
            font=("Helvetica", 11),
            bg="#f0f4f8",
            fg="#27ae60"         # green color for result
        )
        self.category_label.grid(row=0, column=1, sticky="w", padx=10)

        # Confidence score row
        tk.Label(
            result_frame,
            text="Confidence Score:",
            font=("Helvetica", 11, "bold"),
            bg="#f0f4f8",
            fg="#2c3e50"
        ).grid(row=1, column=0, sticky="w", pady=5)

        self.confidence_label = tk.Label(
            result_frame,
            text="—",
            font=("Helvetica", 11),
            bg="#f0f4f8",
            fg="#e67e22"         # orange color for score
        )
        self.confidence_label.grid(row=1, column=1, sticky="w", padx=10)

        # Confidence progress bar
        self.progress_bar = ttk.Progressbar(
            result_frame,
            length=400,
            mode="determinate"   # fills up based on value
        )
        self.progress_bar.grid(row=2, column=0, columnspan=2, pady=10)

        # Save to folder button (hidden until classification is done)
        self.save_btn = tk.Button(
            result_frame,
            text="💾  Save to Category Folder",
            font=("Helvetica", 10, "bold"),
            bg="#27ae60",        # green button
            fg="white",
            padx=15,
            pady=8,
            relief="flat",
            cursor="hand2",
            command=self.save_to_folder,
            state="disabled"     # disabled until a resume is classified
        )
        self.save_btn.grid(row=3, column=0, columnspan=2, pady=5)


    def create_folder_section(self):
        """
        Creates the category folders display at the bottom.
        Shows all 6 category folders as clickable buttons.
        """

        # Folder section frame
        folder_frame = tk.LabelFrame(
            self.root,
            text=" Category Folders ",
            font=("Helvetica", 11, "bold"),
            bg="#f0f4f8",
            fg="#2c3e50",
            padx=20,
            pady=15
        )
        folder_frame.pack(fill="x", padx=30, pady=10)

        # Create a button for each category folder
        # Arrange them in a 2-column grid
        for index, category in enumerate(config.CATEGORIES):
            display_name = config.CATEGORY_DISPLAY_NAMES.get(category, category)

            # row = which row (0, 1, 2)
            # column = which column (0 or 1)
            row = index // 2      # 0,0,1,1,2,2
            col = index % 2       # 0,1,0,1,0,1

            # Create folder button
            btn = tk.Button(
                folder_frame,
                text=f"📁  {display_name}",
                font=("Helvetica", 10),
                bg="#ecf0f1",    # light grey
                fg="#2c3e50",
                padx=10,
                pady=8,
                width=25,
                relief="groove",
                cursor="hand2",
                # lambda captures display_name for each button
                command=lambda dn=display_name: self.open_folder(dn)
            )
            btn.grid(row=row, column=col, padx=5, pady=5)


    # No need for create_storage_folders function anymore - fileManager handles it

    # ─────────────────────────────────────────────
    # BUTTON FUNCTIONS
    # ─────────────────────────────────────────────

    def upload_resume(self):
        """
        Opens a file dialog to select a PDF resume.
        Then automatically runs classification.
        """

        # Open file browser - only show PDF files
        pdf_path = filedialog.askopenfilename(
            title="Select a Resume PDF",
            filetypes=[("PDF Files", "*.pdf")]
        )

        # If user selected a file (didn't cancel)
        if pdf_path:
            self.current_pdf_path = pdf_path

            # Show selected filename
            filename = os.path.basename(pdf_path)
            self.file_label.config(
                text=f"Selected: {filename}",
                fg="#2c3e50"
            )

            # Automatically classify the resume
            self.classify()

    def classify(self):
        """
        Runs the classification pipeline on the selected PDF.
        Updates the GUI with the results.
        """

        if not self.current_pdf_path:
            messagebox.showwarning("No File", "Please upload a PDF resume first.")
            return

        # Show loading state
        self.category_label.config(text="Classifying...")
        self.confidence_label.config(text="Please wait...")
        self.root.update()   # refresh GUI immediately

        # Run classification
        result = classify_resume(self.current_pdf_path)

        # Handle errors
        if result['error']:
            messagebox.showerror("Classification Error", result['error'])
            self.category_label.config(text="Error")
            self.confidence_label.config(text="—")
            return

        # Update category label
        self.category_label.config(
            text=result['category'],
            fg="#27ae60"
        )

        # Update confidence label
        confidence = result['confidence'] or 0
        self.confidence_label.config(
            text=f"{confidence}%",
            fg="#e67e22"
        )

        # Update progress bar
        self.progress_bar['value'] = confidence

        # Store result for saving
        self.current_result = result

        # Enable the save button
        self.save_btn.config(state="normal")

    def save_to_folder(self):
        """
        Saves the classified resume using fileManager.
        """

        if not self.current_pdf_path or not hasattr(self, 'current_result'):
            return

        # Use fileManager to save the file
        display_name = self.current_result['category']
        success, message, saved_path = fileManager.save_resume_to_category(
            self.current_pdf_path,
            display_name
        )

        # Show result message
        if success:
            messagebox.showinfo("Saved!", message)
        else:
            messagebox.showerror("Error", message)


    def open_folder(self, display_name):
        """
        Opens the category folder in Windows File Explorer.

        Args:
            display_name (str): the category display name
        """

        folder_path = os.path.join(config.STORAGE_DIR, display_name)

        # Create folder if it doesn't exist yet
        os.makedirs(folder_path, exist_ok=True)

        # Open in Windows File Explorer
        # os.startfile opens a folder in Explorer
        os.startfile(folder_path)

# ═════════════════════════════════════════════════════════════════
# MAIN - Launch the application
# ═════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    # Create the main window
    root = tk.Tk()

    # Create the app
    app = ResumeClassifierApp(root)

    # Start the GUI event loop
    # mainloop() keeps the window open and responds to clicks
    root.mainloop()
