import os
import re
import pandas as pd

MAIN_CSV = "data/annotated_dataset.csv"

def build_row(text, aspect, sentiment_int):
    row = {
        "text": text,
        "category": {0: "Positive", 1: "Negative", 2: "Mixed_feelings"}[sentiment_int],
        "overall_sentiment": sentiment_int,
        "cleaned_text": text,
        "emoji_pos": 0.0, "emoji_neg": 0.0, "emoji_neu": 0.0, "emoji_total": 0.0,
    }
    for asp in ["music", "acting", "storytelling", "cinematography"]:
        if asp == aspect:
            row[f"{asp}_present"] = 1
            row[f"{asp}_sentiment"] = sentiment_int
        else:
            row[f"{asp}_present"] = 0
            row[f"{asp}_sentiment"] = -1
    return row

def parse_storytelling(filepath):
    rows = []
    current_sentiment = None
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if "NEGATIVE REVIEWS" in line:
                current_sentiment = 1
            elif "POSITIVE REVIEWS" in line:
                current_sentiment = 0
            elif "NEUTRAL REVIEWS" in line:
                current_sentiment = 2
            elif line.startswith("["):
                # matches [NEG-001] text
                match = re.match(r"\[.*?\]\s*(.*)", line)
                if match and current_sentiment is not None:
                    text = match.group(1).strip()
                    rows.append(build_row(text, "storytelling", current_sentiment))
    return rows

def parse_cinematography(filepath):
    rows = []
    current_sentiment = None
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if "NEGATIVE" in line and "REVIEWS" in line:
                current_sentiment = 1
            elif "POSITIVE" in line and "REVIEWS" in line:
                current_sentiment = 0
            elif "NEUTRAL" in line and "REVIEWS" in line:
                current_sentiment = 2
            elif re.match(r"^\d+\.", line):
                # matches "1. text"
                match = re.match(r"^\d+\.\s*(.*)", line)
                if match and current_sentiment is not None:
                    text = match.group(1).strip()
                    rows.append(build_row(text, "cinematography", current_sentiment))
    return rows

def main():
    rows = []
    if os.path.exists("storytelling.txt"):
        rows.extend(parse_storytelling("storytelling.txt"))
    if os.path.exists("cinematography.txt"):
        rows.extend(parse_cinematography("cinematography.txt"))
        
    print(f"Parsed {len(rows)} new rows.")
    
    df_main = pd.read_csv(MAIN_CSV)
    existing_texts = set(df_main["cleaned_text"].str.lower().str.strip())
    
    new_rows = []
    for r in rows:
        if r["text"].lower().strip() not in existing_texts:
            new_rows.append(r)
            existing_texts.add(r["text"].lower().strip())
            
    print(f"Adding {len(new_rows)} new unique rows to the dataset.")
    
    df_new = pd.DataFrame(new_rows)
    df_merged = pd.concat([df_main, df_new], ignore_index=True)
    
    for asp in ["music", "acting", "storytelling", "cinematography"]:
        for suffix in ["_present", "_sentiment"]:
            col = f"{asp}{suffix}"
            if col in df_merged.columns:
                df_merged[col] = df_merged[col].fillna(-1).astype(int if suffix == "_sentiment" else float)
                
    df_merged.to_csv(MAIN_CSV, index=False)
    print("Saved updated dataset.")

if __name__ == "__main__":
    main()
