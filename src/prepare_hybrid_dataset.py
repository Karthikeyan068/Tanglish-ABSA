"""
prepare_hybrid_dataset.py
--------------------------
Builds a clean hybrid dataset for the new "combined" training run.

Steps:
1. Load annotated_dataset.csv
2. Deduplicate REAL rows: if the same 50-char prefix appears > MAX_PER_CLUSTER
   times, randomly keep only MAX_PER_CLUSTER of them.
3. Keep ALL 1550 SYN_ rows as-is.
4. Drop is_synthetic flag (treat everything equally).
5. Save to data/hybrid_dataset.csv

Why 50-char prefix?
   Real YouTube comments that came from the same copy-paste chain or the same
   generic actor-fandom template share their opening phrase. 50 chars captures
   that without being sensitive to trailing punctuation differences.
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

import os
import pandas as pd
import numpy as np

MAX_PER_CLUSTER = 3   # keep at most this many rows per near-duplicate cluster

df = pd.read_csv("data/annotated_dataset.csv")

df["is_synthetic"] = df["is_synthetic"].fillna(0).astype(int)

real_df  = df[df["is_synthetic"] == 0].copy()
synth_df = df[df["is_synthetic"] == 1].copy()

print(f"Input  → Real: {len(real_df)} | Synthetic: {len(synth_df)} | Total: {len(df)}")

# ── Deduplicate real rows ─────────────────────────────────────────────────────
# Build a 50-char fingerprint from the cleaned text
if "text" in real_df.columns:
    text_col = "text"
elif "review" in real_df.columns:
    text_col = "review"
else:
    text_col = real_df.columns[0]
    print(f"[WARN] Could not find 'text' column, using '{text_col}'")

real_df["_fp"] = (
    real_df[text_col]
    .fillna("")
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str[:50]
)

before = len(real_df)
# Within each fingerprint cluster, keep MAX_PER_CLUSTER rows (random sample, seed=42)
real_dedup = (
    real_df
    .groupby("_fp", group_keys=False)
    .apply(lambda g: g.sample(min(len(g), MAX_PER_CLUSTER), random_state=42))
    .reset_index(drop=True)
)
real_dedup = real_dedup.drop(columns=["_fp"], errors="ignore")
after = len(real_dedup)

print(f"\nDeduplication → Real rows before: {before}  after: {after}  removed: {before-after}")

# Show which fingerprints were trimmed the most
fp_counts = real_df["_fp"].value_counts()
big_clusters = fp_counts[fp_counts > MAX_PER_CLUSTER]
if len(big_clusters) > 0:
    print(f"\nClusters that were trimmed (showing top 10):")
    for fp, cnt in big_clusters.head(10).items():
        print(f"  [{cnt} → kept {MAX_PER_CLUSTER}]  '{fp}...'")

# ── Combine and report per-aspect class distribution ──────────────────────────
# Drop is_synthetic — in this run everything is treated equally
synth_clean = synth_df.drop(columns=["_fp"], errors="ignore")
real_clean  = real_dedup.drop(columns=["_fp"], errors="ignore")

combined = pd.concat([real_clean, synth_clean], ignore_index=True)

aspect_cols = ["music_sentiment", "acting_sentiment",
               "storytelling_sentiment", "cinematography_sentiment"]
aspect_names = ["Music", "Acting", "Storytelling", "Cinematography"]

print(f"\nCombined dataset: {len(combined)} rows")
print("\n=== Per-Aspect Class Distribution in Combined Dataset ===")
for col, name in zip(aspect_cols, aspect_names):
    if col not in combined.columns:
        print(f"  [{name}] column not found, skipping")
        continue
    counts = combined[combined[col] != -1][col].value_counts().sort_index()
    label_map = {0: "Pos", 1: "Neg", 2: "Neu"}
    dist_str = " | ".join([f"{label_map.get(int(k), k)}: {v}" for k, v in counts.items()])
    print(f"  {name:<16}: {dist_str}")

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs("data", exist_ok=True)
out_path = "data/hybrid_dataset.csv"
combined.to_csv(out_path, index=False)
print(f"\n[OK] Saved hybrid dataset → {out_path}  ({len(combined)} rows)")
