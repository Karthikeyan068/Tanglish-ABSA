"""
merge_and_verify.py
-------------------
Safely merges minority_examples.csv into annotated_dataset.csv and prints:
  - Before/After class distribution per aspect
  - Label consistency check
  - Fold viability check (are all classes representable in 5-fold CV?)
"""

import os
import sys
import pandas as pd
import numpy as np

ASPECTS = ["music", "acting", "storytelling", "cinematography"]
ASPECT_SENTIMENT_COLS = [f"{a}_sentiment" for a in ASPECTS]
LABEL_MAP = {0: "Positive", 1: "Negative", 2: "Neutral", -1: "Not-mentioned"}

MAIN_CSV   = os.path.join("data", "annotated_dataset.csv")
NEW_CSV    = os.path.join("data", "minority_examples.csv")
OUTPUT_CSV = os.path.join("data", "annotated_dataset.csv")  # overwrites in-place

def print_distribution(df, label=""):
    print(f"\n{'='*55}")
    print(f"  Distribution: {label}  (total rows: {len(df)})")
    print(f"{'='*55}")
    for col, asp in zip(ASPECT_SENTIMENT_COLS, ASPECTS):
        counts = df[col].value_counts().sort_index()
        parts = []
        for k, v in counts.items():
            parts.append(f"{LABEL_MAP.get(int(k), '?')}: {int(v)}")
        print(f"  {asp.capitalize():<16}: {' | '.join(parts)}")

def check_label_integrity(df):
    print("\n[CHECK] Label integrity...")
    valid_vals = {-1, 0, 1, 2}
    all_ok = True
    for col in ASPECT_SENTIMENT_COLS:
        unique = set(df[col].dropna().unique())
        bad = unique - valid_vals
        if bad:
            print(f"  ERROR: {col} has unexpected values: {bad}")
            all_ok = False
    if all_ok:
        print("  All sentiment labels are valid {-1, 0, 1, 2}.")

def check_fold_viability(df, n_folds=5):
    print(f"\n[CHECK] Fold viability for {n_folds}-fold CV...")
    print("  (A class needs >= n_folds examples to appear in every fold)")
    for col, asp in zip(ASPECT_SENTIMENT_COLS, ASPECTS):
        counts = df[df[col] != -1][col].value_counts().sort_index()
        for k, v in counts.items():
            label = LABEL_MAP.get(int(k), '?')
            status = "OK" if v >= n_folds else f"WARNING - only {v} examples, may not appear in every fold"
            print(f"  {asp.capitalize():<16} {label:<10}: {v:>4}  [{status}]")

def main():
    # ── Load both files ──────────────────────────────────────────────────────
    if not os.path.exists(MAIN_CSV):
        print(f"ERROR: Main CSV not found at {MAIN_CSV}")
        sys.exit(1)
    if not os.path.exists(NEW_CSV):
        print(f"ERROR: New examples CSV not found at {NEW_CSV}")
        sys.exit(1)

    df_main = pd.read_csv(MAIN_CSV)
    df_new  = pd.read_csv(NEW_CSV)

    print(f"Loaded main dataset   : {len(df_main)} rows")
    print(f"Loaded new examples   : {len(df_new)} rows")

    # ── Show before distribution ─────────────────────────────────────────────
    print_distribution(df_main, label="BEFORE merge")

    # ── Merge ────────────────────────────────────────────────────────────────
    df_merged = pd.concat([df_main, df_new], ignore_index=True)
    df_merged = df_merged.drop_duplicates(subset=["cleaned_text"]).reset_index(drop=True)
    print(f"\nAfter merge + dedup   : {len(df_merged)} rows")

    # ── Show after distribution ──────────────────────────────────────────────
    print_distribution(df_merged, label="AFTER merge")

    # ── Integrity checks ─────────────────────────────────────────────────────
    check_label_integrity(df_merged)
    check_fold_viability(df_merged)

    # ── Save ─────────────────────────────────────────────────────────────────
    df_merged.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[DONE] Saved merged dataset to {OUTPUT_CSV}")
    print("       You can now re-run: python src/train.py --model_name ./xlm-roberta-tanglish")

if __name__ == "__main__":
    main()
