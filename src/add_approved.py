"""
add_approved.py
---------------
Reads data/mined_candidates.csv (after you've filled the 'approve' column),
formats approved rows into the annotated_dataset.csv schema, merges them,
and prints the new class distribution per aspect.

Usage:
    python src/add_approved.py
"""

import os
import sys
import pandas as pd

CANDIDATES_CSV = "data/mined_candidates.csv"
MINORITY_CSV   = "data/minority_examples.csv"
MAIN_CSV       = "data/annotated_dataset.csv"

ASPECTS = ["music", "acting", "storytelling", "cinematography"]
SENTIMENT_MAP = {"Negative (1)": 1, "Negative": 1, "1": 1,
                 "Neutral (2)":  2, "Neutral":  2, "2": 2,
                 "Positive (0)": 0, "Positive": 0, "0": 0}
LABEL_MAP = {0: "Positive", 1: "Negative", 2: "Neutral", -1: "Not-mentioned"}

def build_row(text, aspect, sentiment_int):
    """Build a full annotated_dataset.csv-compatible row dict."""
    row = {
        "text": text,
        "category": {0: "Positive", 1: "Negative", 2: "Mixed_feelings"}[sentiment_int],
        "overall_sentiment": sentiment_int,
        "cleaned_text": text,
        "emoji_pos": 0.0, "emoji_neg": 0.0, "emoji_neu": 0.0, "emoji_total": 0.0,
    }
    for asp in ASPECTS:
        if asp == aspect:
            row[f"{asp}_present"]   = 1
            row[f"{asp}_sentiment"] = sentiment_int
        else:
            row[f"{asp}_present"]   = 0
            row[f"{asp}_sentiment"] = -1
    return row

def print_distribution(df, label=""):
    print(f"\n{'='*55}")
    print(f"  Distribution: {label}  (total rows: {len(df)})")
    print(f"{'='*55}")
    for asp in ASPECTS:
        col = f"{asp}_sentiment"
        if col not in df.columns:
            continue
        counts = df[col].value_counts().sort_index()
        parts = [f"{LABEL_MAP.get(int(k), '?')}: {int(v)}" for k, v in counts.items()]
        print(f"  {asp.capitalize():<16}: {' | '.join(parts)}")

def main():
    # ── Load main dataset ─────────────────────────────────────────────────
    if not os.path.exists(MAIN_CSV):
        print(f"ERROR: Main dataset not found at {MAIN_CSV}"); sys.exit(1)
    df_main = pd.read_csv(MAIN_CSV)
    existing_texts = set(df_main["cleaned_text"].str.lower().str.strip())

    new_rows = []

    # ── Load pre-built minority examples (always include these) ──────────
    if os.path.exists(MINORITY_CSV):
        df_minority = pd.read_csv(MINORITY_CSV)
        added_minority = 0
        for _, row in df_minority.iterrows():
            if str(row.get("cleaned_text", "")).lower().strip() not in existing_texts:
                new_rows.append(row.to_dict())
                existing_texts.add(str(row["cleaned_text"]).lower().strip())
                added_minority += 1
        print(f"[INFO] Added {added_minority} rows from minority_examples.csv")

    # ── Load mined + approved candidates ─────────────────────────────────
    if os.path.exists(CANDIDATES_CSV):
        df_cand = pd.read_csv(CANDIDATES_CSV)

        # Support various YES spellings
        approved = df_cand[
            df_cand["approve"].astype(str).str.strip().str.upper().isin(["YES", "Y", "1", "TRUE"])
        ]
        print(f"[INFO] Found {len(approved)} approved rows in mined_candidates.csv")

        skipped_dup = 0
        skipped_label = 0
        for _, row in approved.iterrows():
            text = str(row.get("text", "")).strip()
            aspect = str(row.get("aspect", "")).strip().lower()
            raw_sent = str(row.get("suggested_sentiment", "")).strip()

            sentiment_int = SENTIMENT_MAP.get(raw_sent)
            if sentiment_int is None:
                print(f"  [WARN] Unrecognised sentiment '{raw_sent}' for: {text[:60]} — skipping")
                skipped_label += 1
                continue

            if text.lower() in existing_texts:
                skipped_dup += 1
                continue

            if aspect not in ASPECTS:
                print(f"  [WARN] Unknown aspect '{aspect}' — skipping")
                continue

            new_rows.append(build_row(text, aspect, sentiment_int))
            existing_texts.add(text.lower())

        if skipped_dup:
            print(f"[INFO] Skipped {skipped_dup} duplicate texts already in dataset")
        if skipped_label:
            print(f"[INFO] Skipped {skipped_label} rows with unrecognised sentiment labels")
    else:
        print(f"[INFO] No mined candidates file found at {CANDIDATES_CSV} — skipping")

    if not new_rows:
        print("\n[DONE] No new rows to add. Nothing changed.")
        return

    # ── Merge and save ────────────────────────────────────────────────────
    print_distribution(df_main, label="BEFORE merge")

    df_new   = pd.DataFrame(new_rows)
    df_merged = pd.concat([df_main, df_new], ignore_index=True)

    # Ensure column dtypes are consistent
    for asp in ASPECTS:
        for suffix in ["_present", "_sentiment"]:
            col = f"{asp}{suffix}"
            if col in df_merged.columns:
                df_merged[col] = df_merged[col].fillna(-1).astype(int if suffix == "_sentiment" else float)

    df_merged.to_csv(MAIN_CSV, index=False)
    print_distribution(df_merged, label="AFTER merge")

    print(f"\n[DONE] Added {len(new_rows)} new rows. Saved to {MAIN_CSV}")
    print("       Now run: python src/train.py --model_name ./xlm-roberta-tanglish")

if __name__ == "__main__":
    main()
