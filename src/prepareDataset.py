import pandas as pd
import sys
import os

# Add project root to path so we can import config.py
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ─────────────────────────────────────────────
# STEP 1: Load the raw dataset
# ─────────────────────────────────────────────
print("Loading raw dataset...")
df = pd.read_csv(os.path.join(config.DATASET_RAW_DIR, "Resume.csv"))
print(f"Total resumes loaded: {len(df)}")

# ─────────────────────────────────────────────
# STEP 2: Filter only our 6 categories
# ─────────────────────────────────────────────
print(f"\nFiltering for categories: {config.CATEGORIES}")
df_filtered = df[df['Category'].isin(config.CATEGORIES)]
print(f"Resumes after filtering: {len(df_filtered)}")

# ─────────────────────────────────────────────
# STEP 3: Keep only the columns we need
# ─────────────────────────────────────────────
df_filtered = df_filtered[['Resume_str', 'Category']].copy()

# Rename columns for clarity
df_filtered.columns = ['resume_text', 'category']

# ─────────────────────────────────────────────
# STEP 4: Remove empty resumes if any
# ─────────────────────────────────────────────
df_filtered = df_filtered.dropna(subset=['resume_text'])
df_filtered = df_filtered[df_filtered['resume_text'].str.strip() != '']
print(f"Resumes after removing empty entries: {len(df_filtered)}")

# ─────────────────────────────────────────────
# STEP 5: Show category distribution
# ─────────────────────────────────────────────
print("\nCategory distribution:")
print(df_filtered['category'].value_counts())

# ─────────────────────────────────────────────
# STEP 6: Save the filtered dataset
# ─────────────────────────────────────────────
output_path = os.path.join(config.DATASET_PROCESSED_DIR, "filtered_resumes.csv")
df_filtered.to_csv(output_path, index=False)
print(f"\nFiltered dataset saved to: {output_path}")
print("Dataset preparation complete!")
